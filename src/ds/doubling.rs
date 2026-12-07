//! 移植元: https://maspypy.github.io/library/ds/doubling.hpp

use ac_library::Monoid;

// region: Doubling
/// 状態 i から1回の操作で状態 `to` へ移り、モノイドの元 x を積む。これを k 回続けた結果を
/// 前計算した表で O(LOG) で求める。行き先がない状態は `to = None`(そこで止まる)。
pub struct Doubling<M: Monoid, const LOG: usize> {
    to: Vec<Vec<Option<usize>>>,
    dp: Vec<Vec<M::S>>,
}

impl<M: Monoid, const LOG: usize> Doubling<M, LOG> {
    /// `step(i) = (行き先, 積む値)` から作る。
    pub fn new(n: usize, step: impl Fn(usize) -> (Option<usize>, M::S)) -> Self {
        let (t0, d0): (Vec<_>, Vec<_>) = (0..n).map(step).unzip();
        let (mut to, mut dp) = (vec![t0], vec![d0]);
        for k in 0..LOG - 1 {
            let (t, d): (Vec<_>, Vec<_>) = (0..n)
                .map(|v| match to[k][v] {
                    None => (None, dp[k][v].clone()),
                    Some(w) => (to[k][w], M::binary_operation(&dp[k][v], &dp[k][w])),
                })
                .unzip();
            to.push(t);
            dp.push(d);
        }
        Self { to, dp }
    }

    /// i から step 回進んだ (行き先, 積)。途中で行き先がなくなれば `None` と、そこまでの積。
    pub fn calc(&self, i: usize, step: usize) -> (Option<usize>, M::S) {
        let step = step as u64;
        assert!(LOG >= 64 || step < 1 << LOG);
        let (mut i, mut x) = (Some(i), M::identity());
        for k in 0..LOG {
            let Some(v) = i else { break };
            if step & (1 << k) != 0 {
                x = M::binary_operation(&x, &self.dp[k][v]);
                i = self.to[k][v];
            }
        }
        (i, x)
    }

    /// `check(行き先, 積)` が true のまま進める最大の回数。`check(i, 単位元)` は true が前提。
    pub fn max_step(&self, mut i: usize, check: impl Fn(usize, &M::S) -> bool) -> usize {
        let mut x = M::identity();
        let mut step = 0;
        for k in (0..LOG).rev() {
            let Some(j) = self.to[k][i] else { continue };
            let y = M::binary_operation(&x, &self.dp[k][i]);
            if check(j, &y) {
                step |= 1 << k;
                (i, x) = (j, y);
            }
        }
        step
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Additive;

    #[test]
    fn naive() {
        let n = 30;
        let nxt: Vec<Option<usize>> = (0..n).map(|_| (rng(6) > 0).then(|| rng(n as u64) as usize)).collect();
        let w: Vec<i64> = (0..n).map(|_| rng(10) as i64).collect();
        let d = Doubling::<Additive<i64>, 10>::new(n, |i| (nxt[i], w[i]));
        for i in 0..n {
            let (mut v, mut s) = (Some(i), 0);
            for step in 0..300u64 {
                assert_eq!(d.calc(i, step as usize), (v, s));
                if let Some(u) = v {
                    s += w[u];
                    v = nxt[u];
                }
            }
            let lim = 50;
            let mut v = i;
            let mut s = 0;
            let mut cnt = 0;
            while let Some(u) = nxt[v] {
                if s + w[v] > lim || cnt == 1023 {
                    break;
                }
                s += w[v];
                v = u;
                cnt += 1;
            }
            assert_eq!(d.max_step(i, |_, &x| x <= lim), cnt);
        }
    }
}
