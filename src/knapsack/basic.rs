//! 移植元: https://maspypy.github.io/library/knapsack/subset_sum.hpp
//!         https://maspypy.github.io/library/knapsack/knapsack01.hpp
//!         https://maspypy.github.io/library/knapsack/subset_sum_count.hpp

use crate::ds::bit_array::BitArray;
use std::collections::{BTreeMap, HashMap};

// region: MergeSorted
/// 昇順の2つの列を、昇順の1つの列にまとめる。
fn merge_sorted<T: PartialOrd + Copy>(a: &[T], b: &[T]) -> Vec<T> {
    let mut res = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if b[j] < a[i] {
            res.push(b[j]);
            j += 1;
        } else {
            res.push(a[i]);
            i += 1;
        }
    }
    res.extend_from_slice(&a[i..]);
    res.extend_from_slice(&b[j..]);
    res
}
// endregion

// region: SubsetSum requires=BitArray,MergeSorted
/// 和が target になる添字の集合を1つ。$O(N \max)$。
pub fn subset_sum_solution_1(vals: &[usize], target: usize) -> Option<Vec<usize>> {
    if target == 0 {
        return Some(Vec::new());
    }
    let n = vals.len();
    if n == 0 {
        return None;
    }
    let mx = *vals.iter().max().unwrap();
    let (mut b, mut sb) = (0, 0);
    while b < n && sb + vals[b] <= target {
        sb += vals[b];
        b += 1;
    }
    if b == n && sb != target {
        return None;
    }
    // 和 s を s - off の位置に置く。見るのは (target - mx, target + mx] だけ
    let off = target as i64 - mx as i64 + 1;
    let w = 2 * mx;
    let mut dp = vec![-1i32; w];
    let mut par = vec![-1i32; (n - b) * w];
    dp[(sb as i64 - off) as usize] = b as i32;
    for i in b..n {
        let mut newdp = dp.clone();
        let par = &mut par[(i - b) * w..(i - b + 1) * w];
        let a = vals[i];
        for j in 0..mx {
            if newdp[j + a] < dp[j] {
                newdp[j + a] = dp[j];
                par[j + a] = -2;
            }
        }
        for j in (mx..w).rev() {
            for k in (dp[j].max(0)..newdp[j]).rev() {
                let t = j - vals[k as usize];
                if newdp[t] < k {
                    newdp[t] = k;
                    par[t] = k;
                }
            }
        }
        dp = newdp;
    }
    if dp[mx - 1] == -1 {
        return None;
    }
    let mut used = vec![false; n];
    let (mut i, mut j) = (n, mx - 1);
    while i > b {
        let p = par[(i - 1 - b) * w + j];
        if p == -2 {
            used[i - 1] = !used[i - 1];
            j -= vals[i - 1];
            i -= 1;
        } else if p == -1 {
            i -= 1;
        } else {
            used[p as usize] = !used[p as usize];
            j += vals[p as usize];
        }
    }
    for u in used[..b].iter_mut() {
        *u = !*u;
    }
    Some((0..n).filter(|&i| used[i]).collect())
}

/// 和が target になる添字の集合を1つ。bitset で $O(N \cdot target / 64)$。
pub fn subset_sum_solution_2(vals: &[usize], mut target: usize) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = (0..vals.len()).collect();
    order.sort_by_key(|&i| vals[i]);
    let mut dp = BitArray::new(1, true);
    let mut last = vec![usize::MAX; target + 1];
    for &id in &order {
        if vals[id] > target {
            continue;
        }
        let v = vals[id];
        let mut newdp = dp.clone();
        let new_size = dp.len() + v;
        newdp.resize(new_size);
        newdp.or_to_range(v, new_size, &dp);
        if newdp.len() > target + 1 {
            newdp.resize(target + 1);
        }
        // 今回はじめて作れた和に、使った品物を書いておく
        for i in 0..newdp.dat.len() {
            let mut upd = dp.dat.get(i).copied().unwrap_or(0) ^ newdp.dat[i];
            while upd != 0 {
                last[i << 6 | upd.trailing_zeros() as usize] = id;
                upd &= upd - 1;
            }
        }
        dp = newdp;
    }
    if target >= dp.len() || !dp.get(target) {
        return None;
    }
    let mut ans = Vec::new();
    while target > 0 {
        let i = last[target];
        ans.push(i);
        target -= vals[i];
    }
    Some(ans)
}

/// 和が target になる添字の集合を1つ。同じ値3個を「1個 + 2倍の値1個」にまとめ、
/// 値の種類を $O(\sqrt{sum})$ に減らしてから bitset。$O(sum^{1.5} / 64)$。
pub fn subset_sum_solution_3(vals: &[usize], target: usize) -> Option<Vec<usize>> {
    let sm = vals.iter().sum::<usize>();
    let n = vals.len();
    let mut ids: Vec<Vec<usize>> = vec![Vec::new(); sm + 1];
    for i in 0..n {
        ids[vals[i]].push(i);
    }
    let mut par: Vec<(usize, usize)> = vec![(0, 0); n];
    let (mut grp_vals, mut raw_idx) = (Vec::new(), Vec::new());
    for x in 1..=sm {
        while ids[x].len() >= 3 {
            let (a, b) = (ids[x].pop().unwrap(), ids[x].pop().unwrap());
            ids[2 * x].push(par.len());
            par.push((a, b));
        }
        for &i in &ids[x] {
            grp_vals.push(x);
            raw_idx.push(i);
        }
    }
    let sel = subset_sum_solution_2(&grp_vals, target)?;
    let mut ans = Vec::new();
    for i in sel {
        let mut st = vec![raw_idx[i]];
        while let Some(c) = st.pop() {
            if c < n {
                ans.push(c);
            } else {
                st.push(par[c].0);
                st.push(par[c].1);
            }
        }
    }
    Some(ans)
}

/// 値 v の品物が c 個ある、という形 (v, c) で渡し、和が target になるように各組から使う個数を返す(なければ `None`)。
/// solution_3 と同じく同じ値3個以上を「1個 + 2倍の値1個」にまとめていくので、c が大きくても個数を展開せず
/// $O(sum^{1.5} / 64)$。v は 1 以上。
pub fn subset_sum_bounded(items: &[(usize, usize)], target: usize) -> Option<Vec<usize>> {
    let mut raw: BTreeMap<usize, usize> = BTreeMap::new();
    for &(v, c) in items {
        assert!(v > 0);
        *raw.entry(v).or_default() += c;
    }
    // 値 x の品物 t 個のうち、2個ずつ k 組を 2x へ送り、残り left 個を DP の品物にする
    let mut pool = raw.clone();
    let (mut levels, mut grp_vals) = (Vec::new(), Vec::new());
    while let Some((x, t)) = pool.pop_first() {
        let k = if t >= 3 { (t - 1) / 2 } else { 0 };
        if k > 0 {
            *pool.entry(2 * x).or_default() += k;
        }
        levels.push((x, grp_vals.len()));
        grp_vals.extend(std::iter::repeat_n(x, t - 2 * k));
    }
    let sel = subset_sum_solution_2(&grp_vals, target)?;
    // 値 x の DP 品物のうち使う個数。上の値の組から順に、組で使う個数 → 2倍して下の値の使う個数へ戻す
    let mut left_sel: HashMap<usize, usize> = HashMap::new();
    for i in sel {
        *left_sel.entry(grp_vals[i]).or_default() += 1;
    }
    let mut pairs: HashMap<usize, usize> = HashMap::new();
    let mut raw_used: HashMap<usize, usize> = HashMap::new();
    for &(x, _) in levels.iter().rev() {
        let u = left_sel.get(&x).unwrap_or(&0) + 2 * pairs.get(&(2 * x)).unwrap_or(&0);
        let r = u.min(raw.get(&x).copied().unwrap_or(0));
        raw_used.insert(x, r);
        pairs.insert(x, u - r);
    }
    Some(
        items
            .iter()
            .map(|&(v, c)| {
                let used = raw_used.get_mut(&v).unwrap();
                let take = (*used).min(c);
                *used -= take;
                take
            })
            .collect(),
    )
}

/// 和が target になる添字の集合を1つ。半分全列挙で $O(2^{N/2})$。
pub fn subset_sum_solution_4(vals: &[usize], target: usize) -> Option<Vec<usize>> {
    if target == 0 {
        return Some(Vec::new());
    }
    let n = vals.len();
    let m = n / 2;
    let calc = |l: usize, r: usize| {
        let mut dp = vec![0usize];
        for &a in &vals[l..r] {
            let dp1: Vec<usize> = dp.iter().map(|&v| v + a).collect();
            dp = merge_sorted(&dp, &dp1);
        }
        dp
    };
    let restore = |l: usize, r: usize, v: usize| -> Vec<usize> {
        let k = r - l;
        let mut dp = vec![0usize; 1 << k];
        for i in 0..k {
            for s in 0..1 << i {
                dp[s | 1 << i] = dp[s] + vals[l + i];
            }
        }
        let s = dp.iter().position(|&x| x == v).unwrap();
        (0..k).filter(|&i| s & (1 << i) != 0).map(|i| l + i).collect()
    };
    let (dp1, dp2) = (calc(0, m), calc(m, n));
    let mut t = 0;
    for s in (0..dp1.len()).rev() {
        while t + 1 < dp2.len() && dp1[s] + dp2[t + 1] <= target {
            t += 1;
        }
        if dp1[s] + dp2[t] == target {
            let mut res = restore(0, m, dp1[s]);
            res.extend(restore(m, n, dp2[t]));
            return Some(res);
        }
    }
    None
}

/// 和が target になる添字の集合を1つ(なければ `None`)。4つの解法から、見積もりが一番小さいものを選ぶ。
pub fn subset_sum(vals: &[usize], target: usize) -> Option<Vec<usize>> {
    if target == 0 {
        return Some(Vec::new());
    }
    let n = vals.len();
    if n == 0 {
        return None;
    }
    let mx = *vals.iter().max().unwrap();
    // 元のコメントのとおり、しきい値は調整していない
    let x1 = n as f64 * mx as f64;
    let x2 = n as f64 * target as f64 / 500.0;
    let x3 = vals.iter().map(|&v| v as f64).sum::<f64>().powf(1.5) / 500.0;
    let x4 = 2f64.powf(0.5 * n as f64);
    let mi = x1.min(x2).min(x3).min(x4);
    if x1 == mi {
        subset_sum_solution_1(vals, target)
    } else if x2 == mi {
        subset_sum_solution_2(vals, target)
    } else if x3 == mi {
        subset_sum_solution_3(vals, target)
    } else {
        subset_sum_solution_4(vals, target)
    }
}
// endregion

// region: Knapsack01 requires=MergeSorted
/// 品物の選び方 $2^n$ 通りの (重さ, 価値) を重さの昇順に並べる。
/// `remove_extra = true` なら、重さが増えると価値も真に増えるものだけ残す。
pub fn knapsack01_gen_all(weight: &[i64], val: &[i64], remove_extra: bool) -> Vec<(i64, i64)> {
    let mut dp = vec![(0, 0)];
    for i in 0..weight.len() {
        let tmp: Vec<(i64, i64)> = dp.iter().map(|&(w, v)| (w + weight[i], v + val[i])).collect();
        dp = merge_sorted(&dp, &tmp);
    }
    if !remove_extra {
        return dp;
    }
    let mut res: Vec<(i64, i64)> = Vec::with_capacity(dp.len());
    for (w, v) in dp {
        while res.last().is_some_and(|l| l.0 == w) {
            res.pop();
        }
        if res.last().is_some_and(|l| l.1 >= v) {
            continue;
        }
        res.push((w, v));
    }
    res
}

/// 重さの和が lim 以下で価値の和を最大にする。半分全列挙・重さの DP・価値の DP から、見積もりが小さいものを選ぶ。
pub fn knapsack01(weight: &[i64], val: &[i64], lim: i64) -> i64 {
    let n = weight.len();
    assert_eq!(val.len(), n);
    let lim = lim.min(weight.iter().sum());
    let sum_val: i64 = val.iter().sum();
    let t1 = 2f64.ln() * n as f64 * 0.5;
    let t2 = ((n + 1) as f64 * (lim + 1) as f64).ln();
    let t3 = ((n + 1) as f64 * (sum_val + 1) as f64).ln();
    let t = t1.min(t2).min(t3);
    if t == t1 {
        // 半分全列挙 + 尺取り法
        let dp1 = knapsack01_gen_all(&weight[..n / 2], &val[..n / 2], true);
        let dp2 = knapsack01_gen_all(&weight[n / 2..], &val[n / 2..], true);
        let mut q = dp2.len();
        let mut ans = 0;
        for &(w, v) in &dp1 {
            while q > 0 && w + dp2[q - 1].0 > lim {
                q -= 1;
            }
            if q == 0 {
                break;
            }
            ans = ans.max(v + dp2[q - 1].1);
        }
        ans
    } else if t == t2 {
        // 重さごとの最大の価値
        let mut dp = vec![0i64; lim as usize + 1];
        let mut total = 0;
        for k in 0..n {
            let (w, mx) = (weight[k] as usize, (lim - weight[k]).min(total));
            for i in (0..=mx).rev() {
                let i = i as usize;
                dp[i + w] = dp[i + w].max(dp[i] + val[k]);
            }
            total += weight[k];
        }
        *dp.iter().max().unwrap()
    } else {
        // 価値ごとの最小の重さ
        let mut dp = vec![lim + 1; sum_val as usize + 1];
        dp[0] = 0;
        let mut total = 0;
        for k in 0..n {
            let v = val[k] as usize;
            for i in (0..=total).rev() {
                dp[i + v] = dp[i + v].min(dp[i] + weight[k]);
            }
            total += v;
        }
        (0..=total).rev().find(|&i| dp[i] <= lim).unwrap() as i64
    }
}
// endregion

// region: SubsetSumCount requires=MergeSorted
/// 部分集合 $2^N$ 通りのうち、和が [lo, hi) に入るものの個数。半分全列挙で $O(2^{N/2})$。
pub fn subset_sum_count(a: &[i64], lo: i64, hi: i64) -> usize {
    let all_sums = |a: &[i64]| {
        let mut dp = vec![0i64];
        for &x in a {
            let dp1: Vec<i64> = dp.iter().map(|&t| t + x).collect();
            dp = merge_sorted(&dp, &dp1);
        }
        dp
    };
    let (dp1, dp2) = (all_sums(&a[..a.len() / 2]), all_sums(&a[a.len() / 2..]));
    // 和が lim 未満の個数
    let f = |lim: i64| {
        let mut q = dp2.len();
        let mut res = 0u64;
        for &x in &dp1 {
            while q > 0 && x + dp2[q - 1] >= lim {
                q -= 1;
            }
            res += q as u64;
        }
        res
    };
    (f(hi) - f(lo)) as usize
}

/// `subset_sum_count` を、使う個数ごとに。返り値の k 番目が k 個使う場合の数。
pub fn subset_sum_count_by_size(a: &[i64], lo: i64, hi: i64) -> Vec<usize> {
    let n = a.len();
    let all_sums = |a: &[i64]| {
        let mut dp = vec![(0i64, 0usize)];
        for &x in a {
            let dp1: Vec<(i64, usize)> = dp.iter().map(|&(t, c)| (t + x, c + 1)).collect();
            dp = merge_sorted(&dp, &dp1);
        }
        let mut res = vec![Vec::new(); a.len() + 1];
        for (t, c) in dp {
            res[c].push(t);
        }
        res
    };
    let (dp1, dp2) = (all_sums(&a[..n / 2]), all_sums(&a[n / 2..]));
    let f = |lim: i64| {
        let mut res = vec![0u64; n + 1];
        for (s1, xs) in dp1.iter().enumerate() {
            for (s2, ys) in dp2.iter().enumerate() {
                let mut q = ys.len();
                for &x in xs {
                    while q > 0 && x + ys[q - 1] >= lim {
                        q -= 1;
                    }
                    res[s1 + s2] += q as u64;
                }
            }
        }
        res
    };
    let (c1, c2) = (f(hi), f(lo));
    (0..=n).map(|i| (c1[i] - c2[i]) as usize).collect()
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn subset_sum_bounded_naive() {
        for _ in 0..3000 {
            let n = rng(6) as usize;
            let mx = [3, 10, 40][rng(3) as usize];
            let items: Vec<(usize, usize)> = (0..n)
                .map(|_| (1 + rng(mx) as usize, rng(12) as usize))
                .collect();
            let total: usize = items.iter().map(|&(v, c)| v * c).sum();
            let target = rng(total as u64 + 3) as usize;
            let mut can = vec![false; total + 3];
            can[0] = true;
            for &(v, c) in &items {
                for _ in 0..c {
                    for s in (v..can.len()).rev() {
                        can[s] |= can[s - v];
                    }
                }
            }
            let got = subset_sum_bounded(&items, target);
            assert_eq!(got.is_some(), can[target], "{:?} {}", items, target);
            if let Some(cnt) = got {
                assert!(cnt.iter().zip(&items).all(|(&u, &(_, c))| u <= c));
                assert_eq!(cnt.iter().zip(&items).map(|(&u, &(v, _))| u * v).sum::<usize>(), target);
            }
        }
        // 個数が巨大でも展開せずに解ける
        let cnt = subset_sum_bounded(&[(3, 1 << 40), (7, 4)], 1_000_003).unwrap();
        assert_eq!(3 * cnt[0] + 7 * cnt[1], 1_000_003);
    }

    #[test]
    fn subset_sum_naive() {
        for _ in 0..3000 {
            let n = rng(13) as usize;
            let mx = [3, 10, 60][rng(3) as usize];
            let vals: Vec<usize> = (0..n).map(|_| (rng(mx) + (rng(4) > 0) as u64) as usize).collect();
            let total: usize = vals.iter().sum();
            let target = rng(total as u64 + 3) as usize;
            let mut can = vec![false; (total + 3) + 1];
            can[0] = true;
            for &v in &vals {
                for s in (v..can.len()).rev() {
                    can[s] |= can[s - v];
                }
            }
            let sols = [
                subset_sum(&vals, target),
                subset_sum_solution_1(&vals, target),
                subset_sum_solution_2(&vals, target),
                subset_sum_solution_3(&vals, target),
                subset_sum_solution_4(&vals, target),
            ];
            for (k, sol) in sols.iter().enumerate() {
                assert_eq!(
                    sol.is_some(),
                    can[target],
                    "solution {} {:?} {}",
                    k,
                    vals,
                    target
                );
                if let Some(ids) = sol {
                    let mut sorted = ids.clone();
                    sorted.sort_unstable();
                    sorted.dedup();
                    assert_eq!(sorted.len(), ids.len());
                    assert_eq!(ids.iter().map(|&i| vals[i]).sum::<usize>(), target);
                }
            }
        }
    }

    #[test]
    fn knapsack_naive() {
        for _ in 0..2000 {
            let n = rng(12) as usize;
            // 3つの解法のどれもが選ばれるように、重さと価値の大きさを振る
            let (wm, vm) = [(5, 5), (1_000_000, 5), (5, 1_000_000), (1_000_000, 1_000_000)][rng(4) as usize];
            let w: Vec<i64> = (0..n).map(|_| rng(wm) as i64 + (rng(3) > 0) as i64).collect();
            let v: Vec<i64> = (0..n).map(|_| rng(vm) as i64).collect();
            let lim = rng(w.iter().sum::<i64>() as u64 + 2) as i64;
            let mut want = 0;
            for s in 0..1usize << n {
                let (mut sw, mut sv) = (0, 0);
                for i in 0..n {
                    if s & (1 << i) != 0 {
                        sw += w[i];
                        sv += v[i];
                    }
                }
                if sw <= lim {
                    want = want.max(sv);
                }
            }
            assert_eq!(knapsack01(&w, &v, lim), want);
        }
        assert_eq!(
            knapsack01_gen_all(&[2, 1], &[1, 5], false),
            vec![(0, 0), (1, 5), (2, 1), (3, 6)]
        );
        assert_eq!(knapsack01_gen_all(&[2, 1], &[1, 5], true), vec![(0, 0), (1, 5), (3, 6)]);
    }

    #[test]
    fn count_naive() {
        for _ in 0..1000 {
            let n = rng(11) as usize;
            let a: Vec<i64> = (0..n).map(|_| rng(41) as i64 - 20).collect();
            let (x, y) = (rng(200) as i64 - 100, rng(200) as i64 - 100);
            let (lo, hi) = (x.min(y), x.max(y));
            let mut by_size = vec![0usize; n + 1];
            for s in 0..1usize << n {
                let sum: i64 = (0..n).filter(|&i| s & (1 << i) != 0).map(|i| a[i]).sum();
                if lo <= sum && sum < hi {
                    by_size[s.count_ones() as usize] += 1;
                }
            }
            assert_eq!(subset_sum_count(&a, lo, hi), by_size.iter().sum::<usize>());
            assert_eq!(subset_sum_count_by_size(&a, lo, hi), by_size);
        }
    }
}
