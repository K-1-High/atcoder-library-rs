//! 移植元: https://maspypy.github.io/library/other/anulus_scheduling.hpp
//! ほか cuboid_union_volume.hpp, equal_4square_sum_grid.hpp, greedy_coin_counter_example.hpp, magic_square.hpp,
//! min_cost_cycle_interval_permutation.hpp, optimize_1d_beam.hpp, optimize_2d.hpp, solve_hukumenzan.hpp,
//! DFA.hpp, poker.hpp, sliding_puzzle_solver.hpp, connected_dp.hpp

use crate::ds::misc2::IncrementalRectangleUnion;
use crate::random::rng_64;
use crate::seq::basic::inversion;
use ac_library::Dsu;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;
use std::ops::Neg;

// region: AnnulusScheduling
/// 円周上の n 個の位置。位置 i からは dist[i] だけ進める(次は i + dist[i])。1 周以上するのに必要な回数の最小と、
/// そのときの始点を返す。`i + dist[i] <= (i + 1) + dist[i + 1]`(円周で)が成り立つこと。O(n)。
pub fn annulus_scheduling(dist: &[usize]) -> (usize, usize) {
    let n = dist.len();
    for i in 0..n {
        assert!(dist[i] > 0 && dist[i] <= 1 + dist[(i + 1) % n]);
    }
    if let Some(v) = (0..n).find(|&v| dist[v] >= n) {
        return (1, v);
    }
    // end[i] = i から進んで初めて n 以上になる位置、cnt[i] = そこまでの回数
    let (mut end, mut cnt) = (vec![0; n], vec![0; n]);
    for i in (0..n).rev() {
        let j = i + dist[i];
        if j >= n {
            end[i] = j;
            cnt[i] = 1;
        } else {
            end[i] = end[j];
            cnt[i] = cnt[j] + 1;
            if end[i] >= n + i {
                return (cnt[i], i);
            }
        }
    }
    unreachable!()
}
// endregion

// region: CuboidUnionVolume requires=IncrementalRectangleUnion
/// 原点を角に持つ直方体 [0, a] × [0, b] × [0, c] の和集合の体積。z の大きい順に断面の長方形を足していく。O(N log N)。
pub fn cuboid_union_volume(dat: &[(i64, i64, i64)]) -> i64 {
    let mut dat = dat.to_vec();
    dat.sort_by_key(|d| std::cmp::Reverse(d.2));
    let mut iru = IncrementalRectangleUnion::new();
    let (mut vol, mut area) = (0, 0);
    let mut z = 0;
    for (i, &(a, b, c)) in dat.iter().enumerate() {
        if i > 0 {
            vol += (z - c) * area;
        }
        area = iru.add(a, b);
        z = c;
    }
    vol + z * area
}
// endregion

// region: Equal4SquareSumGrid
/// 0, 1, ..., HW - 1 を H × W のマス目に 1 つずつ置いて、どの 2 × 2 の正方形でも 4 つの和が s になるようにする。
/// s が 2(HW - 1) の近く(±3 以内)の場合だけ扱う。作れない・扱えない場合は `None`。
pub fn equal_4square_sum_grid(h: usize, w: usize, s: i64) -> Option<Vec<Vec<i64>>> {
    assert!(h >= 2 && w >= 2);
    let hw = (h * w) as i64;
    let s0 = (hw - 1) * 2;
    if h % 2 == 1 && w % 2 == 0 {
        let a = equal_4square_sum_grid(w, h, s)?;
        return Some((0..h).map(|x| (0..w).map(|y| a[y][x]).collect()).collect());
    }
    // 作れると分かっている |s - s0| の上限。超える s は None を返す
    let ok_range = if h % 2 == 0 && w % 2 == 0 {
        3
    } else if w % 2 == 1 && h % 4 == 2 {
        1
    } else if w % 2 == 1 && h % 4 == 0 {
        2
    } else {
        i64::MAX
    };
    if (s - s0).abs() > ok_range {
        return None;
    }
    if s == s0 + 1 || s == s0 - 2 {
        // 全部を HW - 1 から引くと、和は 2 s0 - s になる
        let a = equal_4square_sum_grid(h, w, 2 * s0 - s)?;
        return Some(
            a.into_iter()
                .map(|row| row.into_iter().map(|v| hw - 1 - v).collect())
                .collect(),
        );
    }
    let mut a = vec![vec![0i64; w]; h];
    if s == s0 {
        for j in 0..w {
            a[j % 2][j] = j as i64;
            a[(j + 1) % 2][j] = hw - 1 - j as i64;
        }
        for i in 2..h {
            for j in 0..w {
                a[i][j] = if (i + j) % 2 == 0 {
                    a[i - 2][j] + w as i64
                } else {
                    a[i - 2][j] - w as i64
                };
            }
        }
        return Some(a);
    }
    if h % 2 == 0 && w % 2 == 0 {
        return None;
    }
    if s == s0 - 1 {
        let mut p = hw - 1;
        for row in a.iter_mut() {
            for v in row.iter_mut() {
                *v = p;
                p = if p >= hw / 2 { hw - 1 - p } else { hw - 2 - p };
            }
        }
        return Some(a);
    }
    if !(w % 2 == 1 && h % 4 == 0 && s == s0 + 2) {
        return None;
    }
    let n = h / 4;
    let mut tmp: Vec<i64> = vec![];
    for i in 0..(2 * n * w) as i64 {
        tmp.push(if i % 2 == 0 { 2 * i } else { hw - 2 * i });
    }
    for i in 0..(n * w) as i64 {
        tmp.push(if i % 2 == 0 { 2 * i + 1 } else { hw - 2 * i - 1 });
    }
    for i in 3 * n * w..4 * n * w {
        tmp.push(hw - tmp[i - n * w]);
    }
    for x in 0..h {
        for y in 0..w {
            a[x][y] = tmp[x * w + y];
        }
    }
    if n % 2 == 0 {
        for row in a.iter_mut().skip(3 * n) {
            row.reverse();
        }
    }
    Some(a)
}
// endregion

// region: GreedyCoinCounterExample
/// 硬貨の額面 `a`(1 を含む)で、「大きい硬貨から使えるだけ使う」貪欲が枚数最小にならない最小の金額を返す。
/// 貪欲が常に最適なら `None`。O(N^3)(Pearson の定理: 候補は O(N^2) 個しかない)。
pub fn greedy_coin_counter_example(a: &[i64]) -> Option<i64> {
    let mut a = a.to_vec();
    a.sort_unstable_by(|x, y| y.cmp(x));
    a.dedup();
    let n = a.len();
    assert!(a[n - 1] == 1);
    let greedy = |mut x: i64| -> i64 {
        let mut cnt = 0;
        for &c in &a {
            cnt += x / c;
            x %= c;
        }
        cnt
    };
    let mut ans: Option<i64> = None;
    let mut s = vec![0i64; n];
    for i in 1..n {
        // 貪欲で a[i-1] - 1 を払ったときの枚数の、i..=j の部分に a[j] を 1 枚足したものが候補
        let mut x = a[i - 1] - 1;
        for j in i..n {
            s[j] = x / a[j];
            x %= a[j];
        }
        let (mut sm, mut m) = (0, 0);
        for j in i..n {
            sm += a[j] * s[j];
            m += s[j];
            if m + 1 < greedy(sm + a[j]) {
                let w = sm + a[j];
                ans = Some(ans.map_or(w, |v| v.min(w)));
            }
        }
    }
    ans
}
// endregion

// region: MagicSquare
/// 奇数 n の魔方陣(1 から n^2 を 1 つずつ使い、行・列・対角線の和が全部等しい)。
pub fn magic_square(n: usize) -> Vec<Vec<usize>> {
    assert!(n % 2 == 1);
    let mut a = vec![vec![0; n]; n];
    let (mut x, mut y) = (0, n / 2);
    for i in 0..n * n {
        a[x][y] = i + 1;
        // 右上へ進む。埋まっていたら 1 つ下へ
        let (mut nx, mut ny) = ((x + n - 1) % n, (y + 1) % n);
        if a[nx][ny] != 0 {
            (nx, ny) = ((x + 1) % n, y);
        }
        (x, y) = (nx, ny);
    }
    a
}
// endregion

// region: MinCostCycleIntervalPermutation
/// 組 (a[i], b[i]) を輪に並べて、Σ |b[i] - a[次]| を最小にする。最小値を返す。O(N log N)。
/// 数直線上の「b[i] から次の a へ移動する」費用で、各区間を左右に通る回数の差と、連結にするための追加ぶんを足す。
pub fn min_cost_cycle_interval_permutation(a: &[i64], b: &[i64]) -> i64 {
    let n = a.len();
    assert!(b.len() == n);
    let mut xs: Vec<i64> = a.iter().chain(b).copied().collect();
    xs.sort_unstable();
    xs.dedup();
    let m = xs.len();
    if m == 0 {
        return 0;
    }
    let idx = |v: i64| xs.binary_search(&v).unwrap();
    let mut uf = Dsu::new(m);
    let (mut lr, mut rl) = (vec![0i64; m], vec![0i64; m]);
    for i in 0..n {
        let (p, q) = (idx(a[i]), idx(b[i]));
        uf.merge(p, q);
        if p < q {
            lr[p] += 1;
            lr[q] -= 1;
        } else {
            rl[q] += 1;
            rl[p] -= 1;
        }
    }
    for i in 0..m - 1 {
        lr[i + 1] += lr[i];
        rl[i + 1] += rl[i];
    }
    let mut ans = 0;
    for i in 0..m - 1 {
        let k = (lr[i] - rl[i]).abs();
        if k > 0 {
            uf.merge(i, i + 1);
        }
        ans += k * (xs[i + 1] - xs[i]);
    }
    // まだつながっていない塊を、短いすき間から往復でつなぐ
    let mut ord: Vec<usize> = (0..m - 1).collect();
    ord.sort_by_key(|&i| xs[i + 1] - xs[i]);
    for i in ord {
        if !uf.same(i, i + 1) {
            uf.merge(i, i + 1);
            ans += 2 * (xs[i + 1] - xs[i]);
        }
    }
    ans
}
// endregion

// region: OptimizeBeam
/// 整数区間 [x1, x2) での f の最小(`MINIMIZE = false` なら最大)を、区間を半分に割っていくビーム探索で探す。
/// 各区間の中点の値が良いものを `beam_width` 個だけ残す。厳密ではない(単峰でない関数向けの近似)。戻り値は (f(x), x)。
pub fn optimize_1d_beam<T, const MINIMIZE: bool>(
    x1: i64,
    x2: i64,
    mut f: impl FnMut(i64) -> T,
    beam_width: usize,
) -> (T, i64)
where
    T: Copy + PartialOrd + Neg<Output = T>,
{
    assert!(x1 < x2 && beam_width > 0);
    let mut make = |l: i64, r: i64| -> (T, i64, i64, i64) {
        // 負の座標でも区間の中に入るように、切り捨ての向きを固定する
        let x = l + (r - l) / 2;
        let v = f(x);
        (if MINIMIZE { v } else { -v }, x, l, r)
    };
    let mut cand = vec![make(x1, x2)];
    let mut best = cand[0];
    loop {
        let mut nxt = vec![];
        for &(v, x, l, r) in &cand {
            if (v, x, l, r) < best {
                best = (v, x, l, r);
            }
            if r - l == 1 {
                continue;
            }
            if l < x {
                nxt.push(make(l, x));
            }
            if x + 1 < r {
                nxt.push(make(x + 1, r));
            }
        }
        if nxt.is_empty() {
            break;
        }
        if nxt.len() > beam_width {
            nxt.select_nth_unstable_by(beam_width, |p, q| p.partial_cmp(q).unwrap());
            nxt.truncate(beam_width);
        }
        cand = nxt;
    }
    (if MINIMIZE { best.0 } else { -best.0 }, best.1)
}

/// 整数の長方形 [x1, x2) × [y1, y2) での f の最小(最大)をビーム探索で探す。
/// (x1, y1) から始めて、大きい歩幅から順に上下左右へ動いた点を足し、良いものを `beam_width` 個残す。近似。
/// 戻り値は (f(x, y), x, y)。
pub fn optimize_2d<T, const MINIMIZE: bool>(
    x1: i64,
    x2: i64,
    y1: i64,
    y2: i64,
    mut f: impl FnMut(i64, i64) -> T,
    beam_width: usize,
) -> (T, i64, i64)
where
    T: Copy + PartialOrd + Neg<Output = T>,
{
    assert!(x1 < x2 && y1 < y2 && beam_width > 0);
    let mut eval = |x: i64, y: i64| -> T {
        let v = f(x1 + x, y1 + y);
        if MINIMIZE { v } else { -v }
    };
    let mut seen: FxHashSet<(i64, i64)> = FxHashSet::default();
    let mut cand = vec![(eval(0, 0), 0i64, 0i64)];
    let (xw, yw) = (x2 - x1, y2 - y1);
    // 幅が大きく違うときのために、歩幅の大きいほうの軸から縮めていく
    let (mut kx, mut ky) = (64 - xw.leading_zeros(), 64 - yw.leading_zeros());
    while kx > 0 || ky > 0 {
        let (mut dx, mut dy) = (0, 0);
        if kx < ky {
            ky -= 1;
            dy = 1i64 << ky;
        } else {
            kx -= 1;
            dx = 1i64 << kx;
        }
        let mut nxt = cand.clone();
        for &(_, x, y) in &cand {
            for (nx, ny) in [(x - dx, y - dy), (x + dx, y + dy)] {
                if 0 <= nx && nx < xw && 0 <= ny && ny < yw && seen.insert((nx, ny)) {
                    nxt.push((eval(nx, ny), nx, ny));
                }
            }
        }
        cand = nxt;
        if cand.len() > beam_width {
            cand.select_nth_unstable_by(beam_width, |p, q| p.partial_cmp(q).unwrap());
            cand.truncate(beam_width);
        }
    }
    let best = cand.iter().copied().min_by(|p, q| p.partial_cmp(q).unwrap()).unwrap();
    (if MINIMIZE { best.0 } else { -best.0 }, x1 + best.1, y1 + best.2)
}
// endregion

// region: SolveHukumenzan
/// 覆面算 A + B = C を全部解く。同じ文字は同じ数字、違う文字は違う数字で、先頭は 0 にならない。
/// (a, b, c) の一覧を返す。文字が 10 種類を超えれば空。
pub fn solve_hukumenzan(a: &str, b: &str, c: &str) -> Vec<(i64, i64, i64)> {
    let mut letters: Vec<u8> = a.bytes().chain(b.bytes()).chain(c.bytes()).collect();
    letters.sort_unstable();
    letters.dedup();
    let k = letters.len();
    let mut res = vec![];
    if k > 10 {
        return res;
    }
    let words: Vec<Vec<usize>> = [a, b, c]
        .iter()
        .map(|w| w.bytes().map(|ch| letters.binary_search(&ch).unwrap()).collect())
        .collect();
    let mut digit = vec![0usize; k];
    let mut used = [false; 10];
    // 文字に数字を 1 つずつ割り当てる
    fn rec(
        i: usize,
        digit: &mut Vec<usize>,
        used: &mut [bool; 10],
        words: &[Vec<usize>],
        res: &mut Vec<(i64, i64, i64)>,
    ) {
        if i == digit.len() {
            if words.iter().any(|w| digit[w[0]] == 0) {
                return;
            }
            let val = |w: &Vec<usize>| w.iter().fold(0i64, |acc, &l| 10 * acc + digit[l] as i64);
            let (x, y, z) = (val(&words[0]), val(&words[1]), val(&words[2]));
            if x + y == z {
                res.push((x, y, z));
            }
            return;
        }
        for d in 0..10 {
            if !used[d] {
                used[d] = true;
                digit[i] = d;
                rec(i + 1, digit, used, words, res);
                used[d] = false;
            }
        }
    }
    rec(0, &mut digit, &mut used, &words, &mut res);
    res
}
// endregion

// region: Dfa requires=Rng
/// 出力ラベルつきの決定性有限オートマトン。状態 0..n、文字 0..sigma。
#[derive(Clone, Debug, PartialEq)]
pub struct Dfa {
    pub n: usize,
    pub sigma: usize,
    pub q0: usize,
    /// nxt[状態][文字]
    pub nxt: Vec<Vec<usize>>,
    /// 状態ごとの出力(受理 / 非受理なら 1 / 0)
    pub output: Vec<i64>,
}

impl Dfa {
    pub fn new(sigma: usize, q0: usize, nxt: Vec<Vec<usize>>, output: Vec<i64>) -> Self {
        let n = nxt.len();
        assert!(n >= 1 && sigma >= 1 && q0 < n && output.len() == n);
        assert!(nxt.iter().all(|r| r.len() == sigma && r.iter().all(|&t| t < n)));
        Dfa {
            n,
            sigma,
            q0,
            nxt,
            output,
        }
    }

    /// 語を読んだあとの状態の出力。
    pub fn calc(&self, word: &[usize]) -> i64 {
        self.output[word.iter().fold(self.q0, |q, &c| self.nxt[q][c])]
    }

    /// 状態数最小の DFA にする(Hopcroft のアルゴリズム、O(n sigma log n))。到達できない状態は取り除かない。
    pub fn minimize(&self) -> Dfa {
        let (n, sigma) = (self.n, self.sigma);
        let mut rev: Vec<Vec<Vec<usize>>> = vec![vec![vec![]; n]; sigma];
        for u in 0..n {
            for c in 0..sigma {
                rev[c][self.nxt[u][c]].push(u);
            }
        }
        // 出力で分けた塊から始める
        let mut mp: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for q in 0..n {
            mp.entry(self.output[q]).or_default().push(q);
        }
        let mut block: Vec<Vec<usize>> = mp.into_values().collect();
        let mut cls = vec![0; n];
        for (id, b) in block.iter().enumerate() {
            for &q in b {
                cls[q] = id;
            }
        }
        let mut que: Vec<usize> = (0..block.len() - 1).collect();
        let mut vis = vec![false; n];
        let mut cnt = vec![0usize; block.len()];
        let (mut touched_v, mut touched_b) = (vec![], vec![]);
        while let Some(b) = que.pop() {
            let a = block[b].clone();
            for c in 0..sigma {
                touched_v.clear();
                touched_b.clear();
                // 文字 c で a に入る状態
                for &v in &a {
                    for &u in &rev[c][v] {
                        if vis[u] {
                            continue;
                        }
                        vis[u] = true;
                        touched_v.push(u);
                        if cnt[cls[u]] == 0 {
                            touched_b.push(cls[u]);
                        }
                        cnt[cls[u]] += 1;
                    }
                }
                for &tb in &touched_b {
                    let x = cnt[tb];
                    if x == block[tb].len() {
                        continue;
                    }
                    // tb を「a に入る / 入らない」で割り、小さいほうを新しい塊にする
                    let (mut xs, mut ys): (Vec<usize>, Vec<usize>) = block[tb].iter().partition(|&&q| vis[q]);
                    if xs.len() < ys.len() {
                        std::mem::swap(&mut xs, &mut ys);
                    }
                    let nb = block.len();
                    for &q in &ys {
                        cls[q] = nb;
                    }
                    block[tb] = xs;
                    block.push(ys);
                    cnt.push(0);
                    que.push(nb);
                }
                for &tb in &touched_b {
                    cnt[tb] = 0;
                }
                for &u in &touched_v {
                    vis[u] = false;
                }
            }
        }
        let m = block.len();
        let nxt: Vec<Vec<usize>> = (0..m)
            .map(|b| (0..sigma).map(|c| cls[self.nxt[block[b][0]][c]]).collect())
            .collect();
        let output: Vec<i64> = (0..m).map(|b| self.output[block[b][0]]).collect();
        Dfa::new(sigma, cls[self.q0], nxt, output)
    }
}

/// 長さ a + b + 1 までの全部の語の出力から、DFA を推測する。
/// `out[i]` は長さ i の語(sigma^i 個、辞書順)の出力。接頭辞として長さ a まで、区別のための接尾辞として長さ b までを使う
/// (状態数が a + 1 以下で、b + 1 文字以内で区別できる DFA なら復元できる)。
/// a が小さすぎる、または `check` で推測が合わなければ `None`。
pub fn infer_dfa(sigma: usize, a: usize, b: usize, out: &[Vec<i64>], check: bool) -> Option<Dfa> {
    let mut pw = vec![1usize; a + b + 2];
    for i in 0..a + b + 1 {
        pw[i + 1] = pw[i] * sigma;
    }
    assert!(out.len() == a + b + 2 && (0..a + b + 2).all(|i| out[i].len() == pw[i]));
    let test: Vec<(usize, usize)> = (0..=b).flat_map(|n| (0..pw[n]).map(move |code| (n, code))).collect();
    let hash_base: Vec<u64> = (0..test.len()).map(|_| rng_64()).collect();
    // 語 x(長さ lx)のあとに各接尾辞を付けたときの出力の列のハッシュ
    let fingerprint = |lx: usize, x: usize| -> u64 {
        test.iter().zip(&hash_base).fold(0u64, |h, (&(lt, t), &base)| {
            h.wrapping_add(base.wrapping_mul((out[lx + lt][x * pw[lt] + t] + 1) as u64))
        })
    };
    let mut id: FxHashMap<u64, usize> = FxHashMap::default();
    let mut rep: Vec<(usize, usize)> = vec![];
    for n in 0..=a {
        for code in 0..pw[n] {
            let h = fingerprint(n, code);
            id.entry(h).or_insert_with(|| {
                rep.push((n, code));
                rep.len() - 1
            });
        }
    }
    let m = rep.len();
    let mut nxt = vec![vec![0; sigma]; m];
    let mut output = vec![0; m];
    for s in 0..m {
        let (lx, x) = rep[s];
        output[s] = out[lx][x];
        for c in 0..sigma {
            // a が小さいと、まだ見ていない状態に出る
            nxt[s][c] = *id.get(&fingerprint(lx + 1, x * sigma + c))?;
        }
    }
    let dfa = Dfa::new(sigma, id[&fingerprint(0, 0)], nxt, output).minimize();
    if check {
        // 渡された全部の語で確かめる
        for len in 0..a + b + 2 {
            for code in 0..pw[len] {
                let mut q = dfa.q0;
                for i in (0..len).rev() {
                    q = dfa.nxt[q][code / pw[i] % sigma];
                }
                if dfa.output[q] != out[len][code] {
                    return None;
                }
            }
        }
    }
    Some(dfa)
}
// endregion

// region: Poker
/// ポーカーの役。大きいほど強い。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PokerCategory {
    HighCard,
    OnePair,
    TwoPair,
    ThreeOfAKind,
    Straight,
    Flush,
    FullHouse,
    FourOfAKind,
    StraightFlush,
}

/// カードは `4 * rank + suit`。rank は 0 = 2, 1 = 3, ..., 8 = T, 9 = J, 10 = Q, 11 = K, 12 = A。suit は 0 = C, 1 = D, 2 = H, 3 = S。
pub fn poker_card(rank: usize, suit: usize) -> u8 {
    assert!(rank < 13 && suit < 4);
    (rank << 2 | suit) as u8
}

/// "AS" や "TC" のような 2 文字からカードを作る。
pub fn poker_card_from_str(s: &str) -> u8 {
    let b = s.as_bytes();
    poker_card(
        b"23456789TJQKA".iter().position(|&c| c == b[0]).unwrap(),
        b"CDHS".iter().position(|&c| c == b[1]).unwrap(),
    )
}

pub fn poker_card_to_string(card: u8) -> String {
    format!(
        "{}{}",
        b"23456789TJQKA"[(card >> 2) as usize] as char,
        b"CDHS"[(card & 3) as usize] as char
    )
}

/// 5 枚の手の強さを 1 つの数にする。大きいほうが強く、同じなら引き分け。上位 4 ビットぶん(>> 20)が役。
pub fn poker_evaluate5(c: [u8; 5]) -> u32 {
    let r: Vec<u32> = c.iter().map(|&x| (x >> 2) as u32).collect();
    let flush = c.iter().all(|&x| x & 3 == c[0] & 3);
    let mask = r.iter().fold(0u32, |m, &x| m | 1 << x);
    let high = |cat: PokerCategory, v: [u32; 5]| -> u32 {
        (cat as u32) << 20 | v[0] << 16 | v[1] << 12 | v[2] << 8 | v[3] << 4 | v[4]
    };
    // ストレートの一番上のランク。A2345 は 5(= 3)が上
    let straight_high = |mask: u32| -> Option<u32> {
        if mask == 1 << 12 | 0b1111 {
            return Some(3);
        }
        (0..=8).find(|&low| mask == 0b11111 << low).map(|low| low + 4)
    };
    // ランクを大きい順に並べる
    let distinct = |cat: PokerCategory, mut mask: u32| -> u32 {
        let mut v = (cat as u32) << 20;
        let mut shift = 16;
        while mask > 0 {
            let top = mask.ilog2();
            v |= top << shift;
            mask ^= 1 << top;
            shift -= 4;
        }
        v
    };
    if mask.count_ones() == 5 {
        return match (flush, straight_high(mask)) {
            (true, Some(s)) => high(PokerCategory::StraightFlush, [s, 0, 0, 0, 0]),
            (true, None) => distinct(PokerCategory::Flush, mask),
            (false, Some(s)) => high(PokerCategory::Straight, [s, 0, 0, 0, 0]),
            (false, None) => distinct(PokerCategory::HighCard, mask),
        };
    }
    let mut cnt = [0u8; 13];
    for &x in &r {
        cnt[x as usize] += 1;
    }
    let (mut quad, mut trip) = (None, None);
    let (mut pairs, mut singles) = (vec![], vec![]);
    for x in (0..13u32).rev() {
        match cnt[x as usize] {
            4 => quad = Some(x),
            3 => trip = Some(x),
            2 => pairs.push(x),
            1 => singles.push(x),
            _ => {}
        }
    }
    singles.resize(3, 0);
    match (quad, trip, pairs.len()) {
        (Some(q), _, _) => high(PokerCategory::FourOfAKind, [q, singles[0], 0, 0, 0]),
        (_, Some(t), 1) => high(PokerCategory::FullHouse, [t, pairs[0], 0, 0, 0]),
        (_, Some(t), _) => high(PokerCategory::ThreeOfAKind, [t, singles[0], singles[1], 0, 0]),
        (_, _, 2) => high(PokerCategory::TwoPair, [pairs[0], pairs[1], singles[0], 0, 0]),
        _ => high(
            PokerCategory::OnePair,
            [pairs[0], singles[0], singles[1], singles[2], 0],
        ),
    }
}

/// `poker_evaluate5` の値から役を取り出す。
pub fn poker_category(value: u32) -> PokerCategory {
    use PokerCategory::*;
    [
        HighCard,
        OnePair,
        TwoPair,
        ThreeOfAKind,
        Straight,
        Flush,
        FullHouse,
        FourOfAKind,
        StraightFlush,
    ][(value >> 20) as usize]
}
// endregion

// region: SlidingPuzzleSolver requires=Inversion
/// スライドパズル(15 パズルの一般化)を解く。盤面 a を b にする手順を、空マスの位置の列(手数 + 1 個)で返す。
/// 空マスは `blank` の値で、ちょうど 1 つ。同じ値の駒が複数あってもよい。解けなければ `None`。
/// 最短手数ではない。O(HW(H + W)) 手。
pub fn sliding_puzzle_solve(a: &[Vec<i64>], b: &[Vec<i64>], blank: i64) -> Option<Vec<(usize, usize)>> {
    let (h, w) = (a.len(), a[0].len());
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    let find = |g: &[Vec<i64>]| -> (usize, usize) {
        for x in 0..h {
            for y in 0..w {
                if g[x][y] == blank {
                    return (x, y);
                }
            }
        }
        panic!("空マスが無い");
    };
    // 両方の空マスを左上へ寄せる
    let to_corner = |g: &mut Vec<Vec<i64>>, (mut x, mut y): (usize, usize)| -> Vec<(usize, usize)> {
        let mut path = vec![];
        while x > 0 {
            path.push((x, y));
            let t = g[x][y];
            g[x][y] = g[x - 1][y];
            g[x - 1][y] = t;
            x -= 1;
        }
        while y > 0 {
            path.push((x, y));
            g[x].swap(y, y - 1);
            y -= 1;
        }
        path
    };
    let (pa, pb) = (find(&a), find(&b));
    let ans_1 = to_corner(&mut a, pa);
    let mut ans_2 = to_corner(&mut b, pb);
    let mid = sps_solve_00(&a, &b)?;
    ans_2.reverse();
    Some(ans_1.into_iter().chain(mid).chain(ans_2).collect())
}

/// 空マスが両方とも左上にある場合。
fn sps_solve_00(a: &[Vec<i64>], b: &[Vec<i64>]) -> Option<Vec<(usize, usize)>> {
    let (h, w) = (a.len(), a[0].len());
    if h == 1 || w == 1 {
        return (a == b).then(|| vec![(0, 0)]);
    }
    let cells: Vec<(usize, usize)> = (0..h).flat_map(|x| (0..w).map(move |y| (x, y))).collect();
    let (mut xya, mut xyb) = (cells.clone(), cells);
    xya.sort_by_key(|&(x, y)| a[x][y]);
    xyb.sort_by_key(|&(x, y)| b[x][y]);
    // 値の小さい順に対応させたとき、置換が偶置換なら解ける
    let check = |xya: &[(usize, usize)]| -> bool {
        if (0..h * w).any(|i| a[xya[i].0][xya[i].1] != b[xyb[i].0][xyb[i].1]) {
            return false;
        }
        let mut to = vec![0usize; h * w];
        for i in 0..h * w {
            to[w * xya[i].0 + xya[i].1] = w * xyb[i].0 + xyb[i].1;
        }
        inversion(&to) % 2 == 0
    };
    if !check(&xya) {
        // 同じ値の駒があれば、その 2 つの対応を入れ替えて偶置換にできる
        let i = (0..h * w - 1).find(|&i| a[xya[i].0][xya[i].1] == a[xya[i + 1].0][xya[i + 1].1])?;
        xya.swap(i, i + 1);
        if !check(&xya) {
            return None;
        }
    }
    let mut goal = vec![vec![(0usize, 0usize); w]; h];
    for i in 0..h * w {
        goal[xya[i].0][xya[i].1] = xyb[i];
    }
    let mut ans = vec![(0, 0)];
    sps_solve_sort(goal, &mut ans, false);
    Some(ans)
}

/// 各マスの駒の行き先を書いた盤面を、全部が自分の位置に来るように並べ替える。行き先が (0, 0) の駒が空マス。
fn sps_solve_sort(mut a: Vec<Vec<(usize, usize)>>, ans: &mut Vec<(usize, usize)>, tr: bool) {
    let (h, w) = (a.len(), a[0].len());
    if h < w {
        // 縦長にして解く
        let t: Vec<Vec<(usize, usize)>> = (0..w)
            .map(|y| (0..h).map(|x| (a[x][y].1, a[x][y].0)).collect())
            .collect();
        return sps_solve_sort(t, ans, !tr);
    }
    let mut pos = vec![vec![(0usize, 0usize); w]; h];
    for x in 0..h {
        for y in 0..w {
            pos[a[x][y].0][a[x][y].1] = (x, y);
        }
    }
    let (mut px, mut py) = pos[0][0];
    // 空マスを (x, y) へ動かす
    macro_rules! ope {
        ($x:expr, $y:expr) => {{
            let (x, y): (usize, usize) = ($x, $y);
            assert!(px.abs_diff(x) + py.abs_diff(y) == 1);
            let t = a[px][py];
            a[px][py] = a[x][y];
            a[x][y] = t;
            ans.push(if tr { (y, x) } else { (x, y) });
            pos[a[px][py].0][a[px][py].1] = (px, py);
            px = x;
            py = y;
            pos[a[px][py].0][a[px][py].1] = (px, py);
        }};
    }
    if h == 2 && w == 2 {
        // 空マスを回し続ければそろう
        while (0..2).any(|x| (0..2).any(|y| a[x][y] != (x, y))) {
            if (px, py) == (0, 0) {
                ope!(1, 0);
            }
            if (px, py) == (1, 0) {
                ope!(1, 1);
            }
            if (px, py) == (1, 1) {
                ope!(0, 1);
            }
            if (px, py) == (0, 1) {
                ope!(0, 0);
            }
        }
        return;
    }
    // 最後の行を、右の列から順にそろえる
    for y in (1..w).rev() {
        if px == h - 1 {
            ope!(px - 1, py);
        }
        while px > pos[h - 1][y].0 + 1 {
            ope!(px - 1, py);
        }
        while px + 1 < pos[h - 1][y].0 {
            ope!(px + 1, py);
        }
        if px == pos[h - 1][y].0 {
            if px == 0 {
                ope!(px + 1, py);
            } else {
                ope!(px - 1, py);
            }
        }
        while py < pos[h - 1][y].1 {
            ope!(px, py + 1);
        }
        while py > pos[h - 1][y].1 {
            ope!(px, py - 1);
        }
        if px == pos[h - 1][y].0 + 1 {
            ope!(px - 1, py);
        }
        // 空マスは目的の駒の真上にいる。駒を列 y まで横に運ぶ
        while pos[h - 1][y].1 < y {
            ope!(px, py + 1);
            ope!(px + 1, py);
            ope!(px, py - 1);
            ope!(px - 1, py);
            ope!(px, py + 1);
        }
        while pos[h - 1][y].1 > y {
            ope!(px, py - 1);
            ope!(px + 1, py);
            ope!(px, py + 1);
            ope!(px - 1, py);
            ope!(px, py - 1);
        }
        // 下へ運ぶ
        while pos[h - 1][y].0 < h - 1 {
            ope!(px, py - 1);
            ope!(px + 1, py);
            ope!(px + 1, py);
            ope!(px, py + 1);
            ope!(px - 1, py);
        }
    }
    // 最後の行の左端
    if px == h - 1 {
        ope!(px - 1, py);
    }
    while px > pos[h - 1][0].0 + 1 {
        ope!(px - 1, py);
    }
    while px + 1 < pos[h - 1][0].0 {
        ope!(px + 1, py);
    }
    if px == pos[h - 1][0].0 {
        if px == 0 {
            ope!(px + 1, py);
        } else {
            ope!(px - 1, py);
        }
    }
    while py < pos[h - 1][0].1 {
        ope!(px, py + 1);
    }
    while py > pos[h - 1][0].1 {
        ope!(px, py - 1);
    }
    if px == pos[h - 1][0].0 + 1 {
        ope!(px - 1, py);
    }
    if pos[h - 1][0].0 < h - 1 {
        while pos[h - 1][0].1 > 0 {
            ope!(px, py - 1);
            ope!(px + 1, py);
            ope!(px, py + 1);
            ope!(px - 1, py);
            ope!(px, py - 1);
        }
        while pos[h - 1][0].0 < h - 2 {
            ope!(px, py + 1);
            ope!(px + 1, py);
            ope!(px + 1, py);
            ope!(px, py - 1);
            ope!(px - 1, py);
        }
        // 左下の角に押し込む決まった手順
        ope!(px + 1, py);
        ope!(px + 1, py);
        ope!(px, py + 1);
        ope!(px - 1, py);
        ope!(px, py - 1);
        ope!(px - 1, py);
        ope!(px, py + 1);
        ope!(px + 1, py);
        ope!(px + 1, py);
        ope!(px, py - 1);
        ope!(px - 1, py);
    }
    let _ = (px, py);
    a.pop();
    sps_solve_sort(a, ans, tr);
}
// endregion

// region: ConnectedDp
/// 連結性 DP の状態。列の各マスについて、選んでいなければ `None`、選んでいれば成分の番号(その成分の最小のマスの添字)。
pub type ConnState = Vec<Option<usize>>;

/// 幅 n の列の状態 `now` の次の列として、マスの選び方 2^n 通りを全部試す。
/// 戻り値は (新しい状態, いまの各マスの成分が新しい状態のどの成分になるか)。次の列につながらず消える成分は `None`。
pub fn connected_dp_next_states(now: &ConnState) -> Vec<(ConnState, ConnState)> {
    let n = now.len();
    let mut res = vec![];
    for s in 0..1usize << n {
        // 0..n が新しい列、n..2n がいまの列
        let mut par: Vec<Option<usize>> = (0..n).map(|i| (s & (1 << i) != 0).then_some(i)).collect();
        par.extend(now.iter().map(|x| x.map(|v| v + n)));
        fn find(par: &mut [Option<usize>], mut x: usize) -> usize {
            while par[x] != Some(x) {
                let p = par[x].unwrap();
                par[x] = par[p];
                x = par[x].unwrap();
            }
            x
        }
        let merge = |par: &mut [Option<usize>], a: usize, b: usize| {
            let (a, b) = (find(par, a), find(par, b));
            if a != b {
                par[a.max(b)] = Some(a.min(b));
            }
        };
        for i in 0..n.saturating_sub(1) {
            if par[i].is_some() && par[i + 1].is_some() {
                merge(&mut par, i, i + 1);
            }
        }
        for i in 0..n {
            if par[i].is_some() && par[n + i].is_some() {
                merge(&mut par, i, n + i);
            }
        }
        for i in 0..2 * n {
            if par[i].is_some() {
                par[i] = Some(find(&mut par, i));
            }
        }
        for i in n..2 * n {
            if par[i].is_some_and(|p| p >= n) {
                par[i] = None;
            }
        }
        res.push((par[..n].to_vec(), par[n..].to_vec()));
    }
    res
}

/// 状態を上下逆にしたもの。
pub fn connected_dp_reverse_state(now: &ConnState) -> ConnState {
    let n = now.len();
    let mut max_i = vec![0; n];
    for i in 0..n {
        if let Some(c) = now[i] {
            max_i[c] = i;
        }
    }
    let mut rev = vec![None; n];
    for i in 0..n {
        if let Some(c) = now[i] {
            rev[n - 1 - i] = Some(n - 1 - max_i[c]);
        }
    }
    rev
}

/// マス目(幅 n の列を並べたもの)の中の連結な領域 1 つを、列ごとに決めていく DP の遷移グラフを作る。
/// 状態 0 は「まだ何も選んでいない」、状態 1 は「領域が終わった」。戻り値は (状態の一覧, 遷移の一覧)。
/// 状態 0 から状態 1 への長さ L の歩道が、n × (L - 1) のマス目の中の空でない連結領域と 1 対 1 に対応する。
/// `merge_reverse` なら上下逆の状態を同じものとして数を減らす。
pub fn connected_dp_graph(n: usize, merge_reverse: bool) -> (Vec<ConnState>, Vec<(usize, usize)>) {
    conn_dp_build(n, merge_reverse, |_, _, _, _| true)
}

/// 同じく、穴が無く、角だけで接する所も無い領域(境界が 1 つの単純な多角形)だけを作る遷移グラフ。
pub fn polygon_dp_graph(n: usize) -> (Vec<ConnState>, Vec<(usize, usize)>) {
    conn_dp_build(n, false, |now, nxt, convert, a| {
        let n = now.len();
        // 角だけで接するのはだめ
        for i in 0..n.saturating_sub(1) {
            let (a1, a2, b1, b2) = (
                now[i].is_some(),
                now[i + 1].is_some(),
                nxt[i].is_some(),
                nxt[i + 1].is_some(),
            );
            if (a1 && !a2 && !b1 && b2) || (!a1 && a2 && b1 && !b2) {
                return false;
            }
        }
        // 空いた領域を閉じる回数と、別々の成分がつながる回数が同じでなければ、穴ができている
        let mut is_new = vec![true; n];
        for c in convert.iter().flatten() {
            is_new[*c] = false;
        }
        let after = (0..n).filter(|&i| nxt[i] == Some(i) && !is_new[i]).count();
        let idx: Vec<usize> = (0..n).filter(|&i| now[i].is_some()).collect();
        let close = idx
            .windows(2)
            .filter(|p| p[1] != p[0] + 1 && (p[0] + 1..p[1]).all(|q| nxt[q].is_some()))
            .count();
        a - close == after
    })
}

fn conn_dp_build(
    n: usize,
    merge_reverse: bool,
    ok: impl Fn(&ConnState, &ConnState, &ConnState, usize) -> bool,
) -> (Vec<ConnState>, Vec<(usize, usize)>) {
    let mut mp: FxHashMap<ConnState, usize> = FxHashMap::default();
    let mut states: Vec<ConnState> = vec![vec![None; n], vec![None; n]];
    let mut edges = vec![];
    mp.insert(states[0].clone(), 0);
    let mut p = 0;
    while p < states.len() {
        if p == 1 {
            edges.push((1, 1));
            p += 1;
            continue;
        }
        let now = states[p].clone();
        for (nxt, convert) in connected_dp_next_states(&now) {
            // いまの成分の数と、次の列につながらずに消える成分の数
            let roots: Vec<usize> = (0..n).filter(|&v| now[v] == Some(v)).collect();
            let a = roots.len();
            let b = roots.iter().filter(|&&v| convert[v].is_none()).count();
            // 成分が消えてよいのは、領域全体が終わるときだけ
            if b >= 2 {
                continue;
            }
            if b == 1 {
                if nxt.iter().all(|x| x.is_none()) {
                    edges.push((p, 1));
                }
                continue;
            }
            if !ok(&now, &nxt, &convert, a) {
                continue;
            }
            let key = if merge_reverse {
                nxt.clone().min(connected_dp_reverse_state(&nxt))
            } else {
                nxt.clone()
            };
            let id = *mp.entry(key).or_insert_with(|| {
                states.push(nxt.clone());
                states.len() - 1
            });
            edges.push((p, id));
        }
        p += 1;
    }
    (states, edges)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn annulus_scheduling_matches_naive() {
        for _ in 0..2000 {
            let n = 1 + rng(12) as usize;
            let cap = 1 + rng(20);
            let wt: Vec<u64> = (0..n).map(|_| 1 + rng(cap)).collect();
            // dist[i] = i から、重みの和が cap 以下でいられる個数
            let dist: Vec<usize> = (0..n)
                .map(|i| {
                    let (mut s, mut k) = (0, 0);
                    while k < 3 * n && s + wt[(i + k) % n] <= cap {
                        s += wt[(i + k) % n];
                        k += 1;
                    }
                    k
                })
                .collect();
            let steps = |s: usize| -> usize {
                let (mut pos, mut total, mut cnt) = (s, 0, 0);
                while total < n {
                    total += dist[pos % n];
                    pos += dist[pos % n];
                    cnt += 1;
                }
                cnt
            };
            let best = (0..n).map(steps).min().unwrap();
            let (cnt, start) = annulus_scheduling(&dist);
            assert_eq!(cnt, best);
            assert_eq!(steps(start), best);
        }
    }

    #[test]
    fn cuboid_union_volume_matches_naive() {
        for _ in 0..500 {
            let dat: Vec<(i64, i64, i64)> = (0..rng(8))
                .map(|_| (rng(7) as i64, rng(7) as i64, rng(7) as i64))
                .collect();
            let mut want = 0;
            for x in 0..7 {
                for y in 0..7 {
                    for z in 0..7 {
                        if dat.iter().any(|&(a, b, c)| x < a && y < b && z < c) {
                            want += 1;
                        }
                    }
                }
            }
            assert_eq!(cuboid_union_volume(&dat), want);
        }
    }

    #[test]
    fn equal_4square_sum_grid_is_valid() {
        for h in 2..=9usize {
            for w in 2..=9usize {
                let s0 = 2 * (h * w) as i64 - 2;
                for s in s0 - 4..=s0 + 4 {
                    let res = equal_4square_sum_grid(h, w, s);
                    if s == s0 {
                        assert!(res.is_some());
                    }
                    let Some(a) = res else { continue };
                    let mut all: Vec<i64> = a.iter().flatten().copied().collect();
                    all.sort();
                    assert_eq!(all, (0..(h * w) as i64).collect::<Vec<_>>(), "{h} {w} {s}");
                    for x in 0..h - 1 {
                        for y in 0..w - 1 {
                            assert_eq!(a[x][y] + a[x + 1][y] + a[x][y + 1] + a[x + 1][y + 1], s, "{h} {w} {s}");
                        }
                    }
                }
            }
        }
        // 小さい盤面は全探索と比べる(作れるのに None を返すのは、扱わない範囲だけ)
        for (h, w) in [(2usize, 2usize), (2, 3), (3, 2), (2, 4), (3, 3)] {
            let n = h * w;
            let mut sums = std::collections::BTreeSet::new();
            let mut p: Vec<i64> = (0..n as i64).collect();
            loop {
                let at = |x: usize, y: usize| p[x * w + y];
                let s = at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1);
                if (0..h - 1)
                    .all(|x| (0..w - 1).all(|y| at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1) == s))
                {
                    sums.insert(s);
                }
                let Some(i) = (0..n - 1).rev().find(|&i| p[i] < p[i + 1]) else {
                    break;
                };
                let j = (i + 1..n).rev().find(|&j| p[j] > p[i]).unwrap();
                p.swap(i, j);
                p[i + 1..].reverse();
            }
            let s0 = 2 * n as i64 - 2;
            for s in s0 - 4..=s0 + 4 {
                if equal_4square_sum_grid(h, w, s).is_some() {
                    assert!(sums.contains(&s));
                }
            }
        }
    }

    #[test]
    fn greedy_coin_matches_naive() {
        for _ in 0..2000 {
            let mut a: Vec<i64> = (0..1 + rng(5)).map(|_| 1 + rng(30) as i64).collect();
            a.push(1);
            let mx = *a.iter().max().unwrap() as usize;
            let lim = 2 * mx + 2;
            let mut dp = vec![0i64; lim + 1];
            for x in 1..=lim {
                dp[x] = a
                    .iter()
                    .filter(|&&c| c as usize <= x)
                    .map(|&c| dp[x - c as usize] + 1)
                    .min()
                    .unwrap();
            }
            let mut sorted = a.clone();
            sorted.sort_by(|x, y| y.cmp(x));
            let greedy = |mut x: i64| {
                let mut cnt = 0;
                for &c in &sorted {
                    cnt += x / c;
                    x %= c;
                }
                cnt
            };
            let want = (1..=lim).find(|&x| greedy(x as i64) != dp[x]).map(|x| x as i64);
            assert_eq!(greedy_coin_counter_example(&a), want, "{a:?}");
        }
    }

    #[test]
    fn magic_square_is_valid() {
        for n in (1..=11usize).step_by(2) {
            let a = magic_square(n);
            let mut all: Vec<usize> = a.iter().flatten().copied().collect();
            all.sort();
            assert_eq!(all, (1..=n * n).collect::<Vec<_>>());
            let s = n * (n * n + 1) / 2;
            for i in 0..n {
                assert_eq!(a[i].iter().sum::<usize>(), s);
                assert_eq!((0..n).map(|j| a[j][i]).sum::<usize>(), s);
            }
            assert_eq!((0..n).map(|i| a[i][i]).sum::<usize>(), s);
            assert_eq!((0..n).map(|i| a[i][n - 1 - i]).sum::<usize>(), s);
        }
    }

    #[test]
    fn min_cost_cycle_interval_permutation_matches_naive() {
        for _ in 0..500 {
            let n = 1 + rng(7) as usize;
            let a: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            let b: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
            // 0 を先頭に固定した全部の並べ方
            let mut best = i64::MAX;
            let mut p: Vec<usize> = (1..n).collect();
            loop {
                let ord: Vec<usize> = std::iter::once(0).chain(p.iter().copied()).collect();
                best = best.min((0..n).map(|i| (b[ord[i]] - a[ord[(i + 1) % n]]).abs()).sum());
                let m = p.len();
                let Some(i) = (0..m.saturating_sub(1)).rev().find(|&i| p[i] < p[i + 1]) else {
                    break;
                };
                let j = (i + 1..m).rev().find(|&j| p[j] > p[i]).unwrap();
                p.swap(i, j);
                p[i + 1..].reverse();
            }
            assert_eq!(min_cost_cycle_interval_permutation(&a, &b), best, "{a:?} {b:?}");
        }
    }

    #[test]
    fn optimize_beam_finds_optimum() {
        for _ in 0..300 {
            // ビーム幅が十分なら全部の点を見るので厳密
            let n = 1 + rng(40) as i64;
            let off = rng(20) as i64 - 10;
            let vals: Vec<i64> = (0..n).map(|_| rng(100) as i64).collect();
            let (v, x) = optimize_1d_beam::<i64, true>(off, off + n, |x| vals[(x - off) as usize], 1000);
            assert_eq!(v, *vals.iter().min().unwrap());
            assert_eq!(vals[(x - off) as usize], v);
            let (v, x) = optimize_1d_beam::<i64, false>(off, off + n, |x| vals[(x - off) as usize], 1000);
            assert_eq!(v, *vals.iter().max().unwrap());
            assert_eq!(vals[(x - off) as usize], v);
            // 凸な関数なら幅が小さくても近い値になる(ここでは幅 4 で厳密になることを確かめる)
            let c = rng(1000) as i64;
            let (v, x) = optimize_1d_beam::<i64, true>(0, 1000, |x| (x - c) * (x - c), 4);
            assert_eq!((v, x), (0, c));
            // 2 次元
            let (h, w) = (1 + rng(8) as i64, 1 + rng(8) as i64);
            let g: Vec<Vec<i64>> = (0..h).map(|_| (0..w).map(|_| rng(100) as i64).collect()).collect();
            let (v, x, y) = optimize_2d::<i64, true>(
                off,
                off + h,
                5,
                5 + w,
                |x, y| g[(x - off) as usize][(y - 5) as usize],
                1000,
            );
            assert_eq!(v, *g.iter().flatten().min().unwrap());
            assert_eq!(g[(x - off) as usize][(y - 5) as usize], v);
            let (cx, cy) = (rng(500) as i64, rng(30) as i64);
            let (v, x, y) = optimize_2d::<i64, false>(0, 500, 0, 30, |x, y| -(x - cx).abs() - (y - cy).abs(), 8);
            assert_eq!((v, x, y), (0, cx, cy));
        }
    }

    #[test]
    fn hukumenzan() {
        assert_eq!(solve_hukumenzan("SEND", "MORE", "MONEY"), [(9567, 1085, 10652)]);
        // A + A = B: 1+1=2, 2+2=4, 3+3=6, 4+4=8
        assert_eq!(
            solve_hukumenzan("A", "A", "B"),
            [(1, 1, 2), (2, 2, 4), (3, 3, 6), (4, 4, 8)]
        );
        assert!(solve_hukumenzan("ABCDEFGHIJK", "A", "B").is_empty());
        assert!(solve_hukumenzan("A", "B", "A").is_empty());
    }

    fn rand_dfa(n: usize, sigma: usize) -> Dfa {
        Dfa::new(
            sigma,
            rng(n as u64) as usize,
            (0..n)
                .map(|_| (0..sigma).map(|_| rng(n as u64) as usize).collect())
                .collect(),
            (0..n).map(|_| rng(2) as i64).collect(),
        )
    }

    #[test]
    fn dfa_minimize_matches_naive() {
        for _ in 0..500 {
            let (n, sigma) = (1 + rng(10) as usize, 1 + rng(3) as usize);
            let d = rand_dfa(n, sigma);
            let m = d.minimize();
            // 素朴な分割の細分(Moore)
            let mut cls: Vec<usize> = d.output.iter().map(|&o| o as usize).collect();
            loop {
                let sig: Vec<Vec<usize>> = (0..n)
                    .map(|q| {
                        std::iter::once(cls[q])
                            .chain((0..sigma).map(|c| cls[d.nxt[q][c]]))
                            .collect()
                    })
                    .collect();
                let mut uniq = sig.clone();
                uniq.sort();
                uniq.dedup();
                let ncls: Vec<usize> = sig.iter().map(|s| uniq.binary_search(s).unwrap()).collect();
                let stable = (0..n).all(|a| (0..n).all(|b| (cls[a] == cls[b]) == (ncls[a] == ncls[b])));
                cls = ncls;
                if stable {
                    break;
                }
            }
            let mut uniq = cls.clone();
            uniq.sort();
            uniq.dedup();
            assert_eq!(m.n, uniq.len());
            for _ in 0..50 {
                let word: Vec<usize> = (0..rng(12)).map(|_| rng(sigma as u64) as usize).collect();
                assert_eq!(d.calc(&word), m.calc(&word));
            }
        }
    }

    #[test]
    fn infer_dfa_recovers() {
        for _ in 0..200 {
            let (n, sigma) = (1 + rng(5) as usize, 1 + rng(2) as usize);
            let d = rand_dfa(n, sigma);
            // 状態数 n なら、長さ n - 1 までの接頭辞で全状態に届き、長さ n - 1 までの接尾辞で区別できる
            let (a, b) = (n, n);
            let out: Vec<Vec<i64>> = (0..a + b + 2)
                .map(|len| {
                    (0..sigma.pow(len as u32))
                        .map(|code| {
                            let word: Vec<usize> = (0..len).rev().map(|i| code / sigma.pow(i as u32) % sigma).collect();
                            d.calc(&word)
                        })
                        .collect()
                })
                .collect();
            let x = infer_dfa(sigma, a, b, &out, true).unwrap();
            for _ in 0..50 {
                let word: Vec<usize> = (0..rng(15)).map(|_| rng(sigma as u64) as usize).collect();
                assert_eq!(d.calc(&word), x.calc(&word));
            }
            assert!(x.n <= d.minimize().n);
        }
    }

    #[test]
    fn poker_matches_naive() {
        // 素朴な評価: (役, 比べる順のランク列)
        let naive = |c: [u8; 5]| -> (u8, Vec<u8>) {
            let mut r: Vec<u8> = c.iter().map(|&x| x >> 2).collect();
            r.sort_by(|a, b| b.cmp(a));
            let flush = c.iter().all(|&x| x & 3 == c[0] & 3);
            let mut groups: Vec<(usize, u8)> = vec![];
            for &x in &r {
                match groups.iter_mut().find(|g| g.1 == x) {
                    Some(g) => g.0 += 1,
                    None => groups.push((1, x)),
                }
            }
            groups.sort_by(|a, b| b.cmp(a));
            let shape: Vec<usize> = groups.iter().map(|g| g.0).collect();
            let key: Vec<u8> = groups.iter().map(|g| g.1).collect();
            let straight = if shape.len() == 5 && r[0] - r[4] == 4 {
                Some(r[0])
            } else if r == [12, 3, 2, 1, 0] {
                Some(3)
            } else {
                None
            };
            match (straight, flush, shape.as_slice()) {
                (Some(s), true, _) => (8, vec![s]),
                (_, _, [4, 1]) => (7, key),
                (_, _, [3, 2]) => (6, key),
                (None, true, _) => (5, key),
                (Some(s), false, _) => (4, vec![s]),
                (_, _, [3, 1, 1]) => (3, key),
                (_, _, [2, 2, 1]) => (2, key),
                (_, _, [2, 1, 1, 1]) => (1, key),
                _ => (0, key),
            }
        };
        let hand = |_: ()| -> [u8; 5] {
            let mut deck: Vec<u8> = (0..52).collect();
            for i in 0..5 {
                let j = i + rng(52 - i as u64) as usize;
                deck.swap(i, j);
            }
            // 役ができやすいように、ランクの種類を絞ることがある
            if rng(2) == 0 {
                let base = rng(9) as u8;
                for i in 0..5 {
                    deck[i] = ((base + rng(5) as u8) << 2) | (rng(if rng(3) == 0 { 1 } else { 4 }) as u8);
                }
                let mut d = deck[..5].to_vec();
                d.sort();
                d.dedup();
                if d.len() < 5 {
                    return [0, 5, 10, 15, 20];
                }
            }
            [deck[0], deck[1], deck[2], deck[3], deck[4]]
        };
        let mut seen = [false; 9];
        for _ in 0..20000 {
            let (h1, h2) = (hand(()), hand(()));
            let (e1, e2) = (poker_evaluate5(h1), poker_evaluate5(h2));
            let (n1, n2) = (naive(h1), naive(h2));
            assert_eq!(poker_category(e1) as u8, n1.0, "{h1:?}");
            assert_eq!(e1.cmp(&e2), n1.cmp(&n2), "{h1:?} {h2:?}");
            seen[n1.0 as usize] = true;
        }
        assert!(seen.iter().all(|&b| b));
        assert_eq!(poker_card_to_string(poker_card_from_str("TS")), "TS");
        let royal = ["TS", "JS", "QS", "KS", "AS"].map(poker_card_from_str);
        assert_eq!(poker_category(poker_evaluate5(royal)), PokerCategory::StraightFlush);
    }

    #[test]
    fn sliding_puzzle_matches_bfs() {
        for it in 0..400 {
            let (h, w) = [(1, 1), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2)][it % 8];
            let kinds = if rng(2) == 0 { h * w } else { 1 + rng(4) as usize };
            let mut flat: Vec<i64> = (1..h * w).map(|i| (i % kinds) as i64).collect();
            flat.push(-1);
            let shuffle = |v: &mut Vec<i64>| {
                for i in (1..v.len()).rev() {
                    v.swap(i, rng(i as u64 + 1) as usize);
                }
            };
            shuffle(&mut flat);
            let a: Vec<Vec<i64>> = flat.chunks(w).map(|c| c.to_vec()).collect();
            let mut fb = flat.clone();
            if rng(2) == 0 {
                shuffle(&mut fb);
            } else {
                // a からでたらめに動かした盤面
                let mut p = fb.iter().position(|&v| v == -1).unwrap();
                for _ in 0..rng(30) {
                    let (x, y) = (p / w, p % w);
                    let cand: Vec<usize> = [
                        (x > 0, p.wrapping_sub(w)),
                        (x + 1 < h, p + w),
                        (y > 0, p.wrapping_sub(1)),
                        (y + 1 < w, p + 1),
                    ]
                    .iter()
                    .filter(|c| c.0)
                    .map(|c| c.1)
                    .collect();
                    if cand.is_empty() {
                        break;
                    }
                    let q = cand[rng(cand.len() as u64) as usize];
                    fb.swap(p, q);
                    p = q;
                }
            }
            let b: Vec<Vec<i64>> = fb.chunks(w).map(|c| c.to_vec()).collect();
            // BFS で到達できるか
            let mut seen = std::collections::BTreeSet::new();
            let mut que = std::collections::VecDeque::new();
            seen.insert(flat.clone());
            que.push_back(flat.clone());
            let mut reach = false;
            while let Some(cur) = que.pop_front() {
                if cur == fb {
                    reach = true;
                    break;
                }
                let p = cur.iter().position(|&v| v == -1).unwrap();
                let (x, y) = (p / w, p % w);
                for (ok, q) in [
                    (x > 0, p.wrapping_sub(w)),
                    (x + 1 < h, p + w),
                    (y > 0, p.wrapping_sub(1)),
                    (y + 1 < w, p + 1),
                ] {
                    if ok {
                        let mut nx = cur.clone();
                        nx.swap(p, q);
                        if seen.insert(nx.clone()) {
                            que.push_back(nx);
                        }
                    }
                }
            }
            match sliding_puzzle_solve(&a, &b, -1) {
                None => assert!(!reach, "{a:?} {b:?}"),
                Some(path) => {
                    assert!(reach);
                    // 手順どおりに動かして b になること
                    let mut cur = a.clone();
                    let (mut px, mut py) = path[0];
                    assert_eq!(cur[px][py], -1);
                    for &(x, y) in &path[1..] {
                        assert_eq!(px.abs_diff(x) + py.abs_diff(y), 1);
                        cur[px][py] = cur[x][y];
                        cur[x][y] = -1;
                        (px, py) = (x, y);
                    }
                    assert_eq!(cur, b);
                }
            }
        }
    }

    /// 0 から 1 への長さ len の歩道の数
    fn count_walks(states: usize, edges: &[(usize, usize)], len: usize) -> u64 {
        let mut dp = vec![0u64; states];
        dp[0] = 1;
        for _ in 0..len {
            let mut nd = vec![0u64; states];
            for &(a, b) in edges {
                nd[b] += dp[a];
            }
            dp = nd;
        }
        dp[1]
    }

    #[test]
    fn connected_dp_counts_match_naive() {
        for n in 1..=3usize {
            for cols in 1..=4usize {
                let cells = n * cols;
                let (mut conn, mut poly) = (0u64, 0u64);
                // (cols + 2) × (n + 2) に余白を付けた盤面で連結性を調べる
                let (hh, ww) = (cols + 2, n + 2);
                let count_comps = |filled: &dyn Fn(usize, usize) -> bool| -> usize {
                    let mut seen = vec![false; hh * ww];
                    let mut c = 0;
                    for s in 0..hh * ww {
                        if seen[s] || !filled(s / ww, s % ww) {
                            continue;
                        }
                        c += 1;
                        seen[s] = true;
                        let mut st = vec![s];
                        while let Some(v) = st.pop() {
                            let (x, y) = (v / ww, v % ww);
                            for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
                                if nx < hh && ny < ww && !seen[nx * ww + ny] && filled(nx, ny) {
                                    seen[nx * ww + ny] = true;
                                    st.push(nx * ww + ny);
                                }
                            }
                        }
                    }
                    c
                };
                for mask in 1usize..1 << cells {
                    let inside = |x: usize, y: usize| {
                        (1..=cols).contains(&x) && (1..=n).contains(&y) && mask & (1 << ((x - 1) * n + (y - 1))) != 0
                    };
                    if count_comps(&inside) != 1 {
                        continue;
                    }
                    conn += 1;
                    if count_comps(&|x, y| !inside(x, y)) == 1 {
                        poly += 1;
                    }
                }
                for merge in [false, true] {
                    let (st, es) = connected_dp_graph(n, merge);
                    assert_eq!(count_walks(st.len(), &es, cols + 1), conn, "{n} {cols} {merge}");
                }
                let (st, es) = polygon_dp_graph(n);
                assert_eq!(count_walks(st.len(), &es, cols + 1), poly, "{n} {cols}");
            }
        }
        // 上下逆をまとめると状態が減る
        assert!(connected_dp_graph(4, true).0.len() < connected_dp_graph(4, false).0.len());
    }
}
