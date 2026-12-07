//! 移植元: https://maspypy.github.io/library/datetime/datetime.hpp
//!         https://maspypy.github.io/library/heuristic/beam_search.hpp
//!         https://maspypy.github.io/library/template/prefix_state_segtree.hpp

use rustc_hash::FxHashMap;
use std::collections::BinaryHeap;
use std::time::Instant;

// region: DateTime
/// グレゴリオ暦の日付。比較は年・月・日の順。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DateTime {
    pub year: i64,
    pub month: usize,
    pub day: usize,
}

impl DateTime {
    const MONTH_DAYS: [usize; 13] = [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

    pub fn new(year: i64, month: usize, day: usize) -> Self {
        Self { year, month, day }
    }

    /// 1 年 1 月 1 日を 0 とした通し日数。
    pub fn to_int(&self) -> i64 {
        let (y, m) = if self.month <= 2 {
            (self.year - 1, self.month as i64 + 12)
        } else {
            (self.year, self.month as i64)
        };
        365 * y + y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400) + 306 * (m + 1) / 10 + self.day as i64 - 429
    }

    /// `to_int` の逆。`x >= 0`。
    pub fn from_int(x: i64) -> Self {
        let mut y = x * 400 / 146097 + 1;
        let mut d = x - DateTime::new(y, 1, 1).to_int();
        let mut m = 1;
        while d >= 28 {
            let k = Self::days_in_month(y, m) as i64;
            if d < k {
                break;
            }
            m += 1;
            d -= k;
            if m == 13 {
                y += 1;
                m = 1;
            }
        }
        DateTime::new(y, m, d as usize + 1)
    }

    /// 曜日。日曜日が 0。
    pub fn weekday(&self) -> usize {
        (self.to_int() + 1).rem_euclid(7) as usize
    }

    /// 次の日へ進める。
    pub fn next_day(&mut self) {
        self.day += 1;
        if self.day > Self::days_in_month(self.year, self.month) {
            self.day = 1;
            self.month += 1;
            if self.month == 13 {
                self.year += 1;
                self.month = 1;
            }
        }
    }

    /// yyyy[sep]mm[sep]dd。
    pub fn to_string_sep(&self, sep: &str) -> String {
        format!("{:04}{sep}{:02}{sep}{:02}", self.year, self.month, self.day)
    }

    pub fn is_leap_year(y: i64) -> bool {
        y % 400 == 0 || (y % 4 == 0 && y % 100 != 0)
    }

    pub fn days_in_month(y: i64, m: usize) -> usize {
        Self::MONTH_DAYS[m] + (m == 2 && Self::is_leap_year(y)) as usize
    }

    pub fn is_valid_date(y: i64, m: usize, d: usize) -> bool {
        (1..=12).contains(&m) && 1 <= d && d <= Self::days_in_month(y, m)
    }
}
// endregion

// region: BeamSearch
/// ビームサーチ・chokudai サーチで扱う状態。
pub trait BeamState: Clone {
    type Score: Ord + Copy;
    type Action: Clone;
    /// 大きいほど良い。
    fn score(&self) -> Self::Score;
    /// Some(h) を返すと、同じ h の状態は点数の高いほうだけ残す。
    /// 同じ状態に何通りも来られる問題で使う。None なら重複除去をしない(速い)。
    fn hash(&self) -> Option<u64> {
        None
    }
    /// これ以上進めない状態か。
    fn is_terminal(&self) -> bool;
    /// 次の状態を全部 `f(行動, 状態)` へ渡す。
    fn generate_next_states(&self, f: &mut dyn FnMut(Self::Action, Self));
}

/// 探索の結果。最良の状態と、そこへ至る行動の列を取り出せる。
/// 状態の本体は展開し終えたら捨て、復元用に (親の番号, 行動) だけを深さごとに残す。
pub struct BeamSearch<S: BeamState> {
    /// tracks[d - 1][i]: 深さ d の i 番目の状態の (深さ d - 1 での親の番号, 行動)
    tracks: Vec<Vec<(usize, S::Action)>>,
    /// 最良の状態の (深さ, 番号) と、その状態
    best: (usize, usize),
    best_state: S,
}

impl<S: BeamState> BeamSearch<S> {
    /// 固定幅ビームサーチ。深さごとに子を全部作り、点数の高い beam_width 個を残す。
    pub fn run(init: S, beam_width: usize) -> Self {
        let mut res = Self {
            tracks: vec![],
            best: (0, 0),
            best_state: init.clone(),
        };
        let mut cur = vec![init];
        loop {
            // 子を集める: (状態, 親の番号, 行動)
            let mut cand: Vec<(S, usize, S::Action)> = vec![];
            let mut seen: FxHashMap<u64, usize> = FxHashMap::default();
            for (i, s) in cur.iter().enumerate() {
                if s.is_terminal() {
                    continue;
                }
                s.generate_next_states(&mut |act, nxt| match nxt.hash() {
                    Some(h) => match seen.get(&h) {
                        Some(&j) => {
                            if cand[j].0.score() < nxt.score() {
                                cand[j] = (nxt, i, act);
                            }
                        }
                        None => {
                            seen.insert(h, cand.len());
                            cand.push((nxt, i, act));
                        }
                    },
                    None => cand.push((nxt, i, act)),
                });
            }
            if cand.is_empty() {
                break;
            }
            // 上位 beam_width 個を選ぶ。全体を並べ替えるより速い(中の順番は揃わない)
            if cand.len() > beam_width {
                cand.select_nth_unstable_by(beam_width, |a, b| b.0.score().cmp(&a.0.score()));
                cand.truncate(beam_width);
            }
            let dep = res.tracks.len() + 1;
            res.tracks.push(cand.iter().map(|c| (c.1, c.2.clone())).collect());
            for (i, c) in cand.iter().enumerate() {
                res.update_best(dep, i, &c.0);
            }
            cur = cand.into_iter().map(|c| c.0).collect();
        }
        res
    }

    /// chokudai サーチ。深さごとに未展開の状態を点数順のキューに持ち、
    /// 「各深さから最良を width 個取り出して展開する」周を time_limit 秒まで繰り返す。
    /// 1 周目で幅 width のビームサーチに近い解ができ、周を重ねるほど実質の幅が広がる。
    /// width = 1 が基本。1 周が速すぎて浅い深さばかり掘るなら大きくする。
    pub fn chokudai(init: S, width: usize, time_limit: f64) -> Self {
        Self::chokudai_capped(init, width, time_limit, usize::MAX)
    }

    /// chokudai と同じだが、各深さのキューを点数の高い max_queue 個までに保つ。
    /// 状態の本体を持つのはキューだけなので、状態が大きくキューが溜まってメモリが足りないときに使う。
    /// 復元用の (親, 行動) は捨てないので、その分は周を重ねるごとに増える。
    pub fn chokudai_capped(init: S, width: usize, time_limit: f64, max_queue: usize) -> Self {
        let start = Instant::now();
        let mut res = Self {
            tracks: vec![],
            best: (0, 0),
            best_state: init.clone(),
        };
        // heaps[d]: 深さ d の未展開の状態 (点数, 番号)。状態は展開したら捨てる
        let mut heaps = vec![BinaryHeap::new()];
        // 終端の状態は展開しない(run と同じ)。初期状態が終端でもそう
        if !init.is_terminal() {
            heaps[0].push(ByScore(init, 0));
        }
        // seen[d]: 深さ d に入れた hash ごとの最高点。これ以下の同じ状態は入れない
        let mut seen: Vec<FxHashMap<u64, S::Score>> = vec![FxHashMap::default()];
        loop {
            for d in 0..heaps.len() {
                for _ in 0..width {
                    let Some(ByScore(s, i)) = heaps[d].pop() else { break };
                    if heaps.len() == d + 1 {
                        heaps.push(BinaryHeap::new());
                        seen.push(FxHashMap::default());
                        res.tracks.push(vec![]);
                    }
                    s.generate_next_states(&mut |act, nxt| {
                        if let Some(h) = nxt.hash() {
                            if seen[d + 1].get(&h).is_some_and(|&sc| sc >= nxt.score()) {
                                return;
                            }
                            seen[d + 1].insert(h, nxt.score());
                        }
                        let id = res.tracks[d].len();
                        res.tracks[d].push((i, act));
                        res.update_best(d + 1, id, &nxt);
                        if !nxt.is_terminal() {
                            heaps[d + 1].push(ByScore(nxt, id));
                        }
                    });
                }
            }
            for h in heaps.iter_mut().filter(|h| h.len() > max_queue) {
                let mut v = std::mem::take(h).into_vec();
                v.select_nth_unstable_by(max_queue, |a, b| b.cmp(a));
                v.truncate(max_queue);
                *h = v.into();
            }
            // 1 周は必ず回すので、時間が足りなくても解は出る
            if start.elapsed().as_secs_f64() > time_limit || heaps.iter().all(|h| h.is_empty()) {
                break;
            }
        }
        res
    }

    fn update_best(&mut self, dep: usize, i: usize, s: &S) {
        if s.score() > self.best_state.score() {
            self.best = (dep, i);
            self.best_state = s.clone();
        }
    }

    /// 見つかった中で点数が最大の状態(全部の深さを通して)。
    pub fn best_state(&self) -> &S {
        &self.best_state
    }

    /// 初期状態から最良の状態までの行動の列。
    pub fn actions(&self) -> Vec<S::Action> {
        let (mut dep, mut i) = self.best;
        let mut res = vec![];
        while dep > 0 {
            let (par, act) = &self.tracks[dep - 1][i];
            res.push(act.clone());
            i = *par;
            dep -= 1;
        }
        res.reverse();
        res
    }
}

/// BinaryHeap で点数の高い順に取り出すための包み。番号は tracks での位置
struct ByScore<S>(S, usize);
impl<S: BeamState> PartialEq for ByScore<S> {
    fn eq(&self, o: &Self) -> bool {
        self.0.score() == o.0.score()
    }
}
impl<S: BeamState> Eq for ByScore<S> {}
impl<S: BeamState> PartialOrd for ByScore<S> {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl<S: BeamState> Ord for ByScore<S> {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.0.score().cmp(&o.0.score())
    }
}
// endregion

// region: PrefixStateSegtree
/// `PrefixStateSegtree` に載せる問題ごとの定義。
pub trait PrefixStateOps: Sized {
    /// 列を左から読んだときの状態(モノイド。区間を読み終えた状態が、その区間の積)。
    type S: Clone;
    /// 読んでいる途中で得られる答え。
    type X: Clone;
    fn state_id() -> Self::S;
    fn state_op(a: &Self::S, b: &Self::S) -> Self::S;
    fn ans_id() -> Self::X;
    /// 手前までの状態が `s` のとき、節点 `v` の区間を読んで得られる答えを `ans` に足す。
    /// 各高さで片方の子にしか再帰しないように書く(もう片方は `seg.state` と `seg.r_ans` で済ませる)。
    fn dfs(seg: &PrefixStateSegtree<Self>, v: usize, s: &Self::S, ans: &mut Self::X);
}

/// 「手前までの状態に応じて答えが変わる」列を扱うセグメント木の骨組み(楼房重建の形)。
/// 節点 v には、区間を最初から読み終えたときの状態 `state[v]` と、
/// 左の子を読み終えた状態から右の子を読んだときの答え `r_ans[v]` を持つ。
/// `dfs` が各高さで片方にしか降りなければ、更新もクエリも O(log² n)。
pub struct PrefixStateSegtree<O: PrefixStateOps> {
    pub n: usize,
    /// 葉は `size + i`、節点 v の子は 2v と 2v + 1
    pub size: usize,
    pub state: Vec<O::S>,
    pub r_ans: Vec<O::X>,
}

impl<O: PrefixStateOps> PrefixStateSegtree<O> {
    /// `f(i)` が位置 i の 1 要素ぶんの状態。
    pub fn new(n: usize, mut f: impl FnMut(usize) -> O::S) -> Self {
        let size = n.next_power_of_two();
        let mut res = Self {
            n,
            size,
            state: vec![O::state_id(); 2 * size],
            r_ans: vec![O::ans_id(); 2 * size],
        };
        for i in 0..n {
            res.state[size + i] = f(i);
        }
        for v in (1..size).rev() {
            res.update(v);
        }
        res
    }

    pub fn set(&mut self, i: usize, s: O::S) {
        let mut v = i + self.size;
        self.state[v] = s;
        while v > 1 {
            v /= 2;
            self.update(v);
        }
    }

    /// 手前までの状態が `s` のとき、`[l, r)` を読み終えた状態と、その間の答え。
    pub fn prod(&self, l: usize, r: usize, mut s: O::S) -> (O::S, O::X) {
        let mut ans = O::ans_id();
        let mut suff = vec![];
        let (mut l, mut r) = (l + self.size, r + self.size);
        while l < r {
            if l & 1 == 1 {
                O::dfs(self, l, &s, &mut ans);
                s = O::state_op(&s, &self.state[l]);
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
            O::dfs(self, v, &s, &mut ans);
            s = O::state_op(&s, &self.state[v]);
        }
        (s, ans)
    }

    fn update(&mut self, v: usize) {
        self.state[v] = O::state_op(&self.state[2 * v], &self.state[2 * v + 1]);
        let mut ans = O::ans_id();
        O::dfs(self, 2 * v + 1, &self.state[2 * v], &mut ans);
        self.r_ans[v] = ans;
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn datetime_roundtrip() {
        let mut d = DateTime::new(1, 1, 1);
        assert_eq!(d.to_int(), 0);
        for x in 0..1_100_000i64 {
            assert_eq!(d.to_int(), x);
            assert_eq!(DateTime::from_int(x), d, "{x}");
            assert!(DateTime::is_valid_date(d.year, d.month, d.day));
            let prev = d;
            d.next_day();
            assert!(prev < d);
        }
        assert_eq!(DateTime::new(2000, 1, 1).weekday(), 6);
        assert_eq!(DateTime::new(2024, 2, 29).weekday(), 4);
        assert_eq!(DateTime::new(2024, 2, 29).to_string_sep("/"), "2024/02/29");
        assert!(
            !DateTime::is_valid_date(2023, 2, 29)
                && !DateTime::is_valid_date(2023, 13, 1)
                && !DateTime::is_valid_date(1900, 2, 29)
        );
    }

    // m 通りの余りを状態に持つ道。点数は「位置と余りと選択」で決まる
    #[derive(Clone)]
    struct Walk<'a> {
        gain: &'a [Vec<[i64; 2]>],
        step: &'a [[usize; 2]],
        m: usize,
        pos: usize,
        r: usize,
        score: i64,
    }

    impl BeamState for Walk<'_> {
        type Score = i64;
        type Action = usize;
        fn score(&self) -> i64 {
            self.score
        }
        fn hash(&self) -> Option<u64> {
            Some((self.pos * self.m + self.r) as u64)
        }
        fn is_terminal(&self) -> bool {
            self.pos == self.gain.len()
        }
        fn generate_next_states(&self, f: &mut dyn FnMut(usize, Self)) {
            for c in 0..2 {
                let mut nxt = self.clone();
                nxt.score += self.gain[self.pos][self.r][c];
                nxt.r = (self.r + self.step[self.pos][c]) % self.m;
                nxt.pos += 1;
                f(c, nxt);
            }
        }
    }

    #[test]
    fn beam_search_finds_optimum_with_wide_beam() {
        for _ in 0..500 {
            let (n, m) = (rng(10) as usize, 1 + rng(5) as usize);
            let gain: Vec<Vec<[i64; 2]>> = (0..n)
                .map(|_| (0..m).map(|_| [rng(21) as i64 - 10, rng(21) as i64 - 10]).collect())
                .collect();
            let step: Vec<[usize; 2]> = (0..n)
                .map(|_| [rng(m as u64) as usize, rng(m as u64) as usize])
                .collect();
            let replay = |acts: &[usize]| {
                let (mut r, mut sc) = (0, 0);
                for (i, &c) in acts.iter().enumerate() {
                    sc += gain[i][r][c];
                    r = (r + step[i][c]) % m;
                }
                sc
            };
            // 途中で止めてもよいので、全部の長さの全部の選び方を試す
            let mut want = 0;
            for len in 0..=n {
                for s in 0..1usize << len {
                    let acts: Vec<usize> = (0..len).map(|i| s >> i & 1).collect();
                    want = want.max(replay(&acts));
                }
            }
            let init = Walk {
                gain: &gain,
                step: &step,
                m,
                pos: 0,
                r: 0,
                score: 0,
            };
            let wide = BeamSearch::run(init.clone(), m);
            assert_eq!(wide.best_state().score, want);
            assert_eq!(replay(&wide.actions()), want);
            // キューが空になるまで回すので、重複を除いた全状態を見て最適になる
            let ch = BeamSearch::chokudai(init.clone(), 1, 10.0);
            assert_eq!(ch.best_state().score, want);
            assert_eq!(replay(&ch.actions()), want);
            let capped = BeamSearch::chokudai_capped(init.clone(), 1, 10.0, 1);
            assert!(capped.best_state().score <= want);
            assert_eq!(replay(&capped.actions()), capped.best_state().score);
            let narrow = BeamSearch::run(init, 1);
            assert!(narrow.best_state().score <= want);
            assert_eq!(replay(&narrow.actions()), narrow.best_state().score);
        }
    }

    // 手前の最大値より真に大きい要素の個数
    struct PrefixMaxCount;
    impl PrefixStateOps for PrefixMaxCount {
        type S = i64;
        type X = usize;
        fn state_id() -> i64 {
            i64::MIN
        }
        fn state_op(a: &i64, b: &i64) -> i64 {
            *a.max(b)
        }
        fn ans_id() -> usize {
            0
        }
        fn dfs(seg: &PrefixStateSegtree<Self>, v: usize, s: &i64, ans: &mut usize) {
            if seg.state[v] <= *s {
                return;
            }
            if v >= seg.size {
                *ans += 1;
            } else if seg.state[2 * v] <= *s {
                Self::dfs(seg, 2 * v + 1, s, ans);
            } else {
                Self::dfs(seg, 2 * v, s, ans);
                *ans += seg.r_ans[v];
            }
        }
    }

    #[test]
    fn prefix_state_segtree_counts_prefix_maxima() {
        for _ in 0..1000 {
            let n = 1 + rng(30) as usize;
            let mut a: Vec<i64> = (0..n).map(|_| rng(15) as i64).collect();
            let mut seg = PrefixStateSegtree::<PrefixMaxCount>::new(n, |i| a[i]);
            for _ in 0..30 {
                let l = rng(n as u64 + 1) as usize;
                let r = l + rng((n - l) as u64 + 1) as usize;
                let s = if rng(3) == 0 { i64::MIN } else { rng(15) as i64 };
                let (mut cur, mut cnt) = (s, 0);
                for &x in &a[l..r] {
                    if x > cur {
                        cur = x;
                        cnt += 1;
                    }
                }
                assert_eq!(seg.prod(l, r, s), (cur, cnt), "{a:?} {l} {r} {s}");
                let (i, x) = (rng(n as u64) as usize, rng(15) as i64);
                a[i] = x;
                seg.set(i, x);
            }
        }
    }
}
