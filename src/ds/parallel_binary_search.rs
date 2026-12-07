//! 移植元: https://maspypy.github.io/library/ds/offline_query/parallel_binary_search.hpp

// region: ParallelBinarySearch
/// 並列二分探索で状態に指示する操作。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PbsOp {
    /// 更新を1つも適用していない状態に戻す
    Init,
    /// t 番目の更新を適用する(t は 0 から順に来る)
    Update(usize),
    /// 今(更新を t 個適用した状態)でクエリ q が成り立つか
    Check(usize),
}

/// 各クエリ q について「更新を t 個適用した状態で check が成り立つ」境目の t を求める。
/// check は t について単調(ok 側から ng 側へ一度だけ変わる)が前提。
/// ok / ng は t の範囲の外側の端でよい(例: 「初めて成り立つ t」なら ok = T + 1、ng = -1)。
/// 返り値は各クエリの ok 側の端。全体で O((T + Q) log T) 回の操作。
/// 関数は `f(op)` 1つで、`Check` のときだけ返り値の bool を見る。
pub fn parallel_binary_search(q: usize, ok: i64, ng: i64, mut f: impl FnMut(PbsOp) -> bool) -> Vec<i64> {
    let mut lo = vec![ok; q];
    let mut hi = vec![ng; q];
    loop {
        let mut ask: Vec<(usize, usize)> = (0..q)
            .filter(|&i| lo[i].abs_diff(hi[i]) > 1)
            .map(|i| ((lo[i] + hi[i]).div_euclid(2) as usize, i))
            .collect();
        if ask.is_empty() {
            return lo;
        }
        ask.sort_unstable();
        f(PbsOp::Init);
        let mut t = 0;
        for (m, i) in ask {
            while t < m {
                f(PbsOp::Update(t));
                t += 1;
            }
            if f(PbsOp::Check(i)) {
                lo[i] = m as i64;
            } else {
                hi[i] = m as i64;
            }
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use ac_library::Dsu;

    #[test]
    fn earliest_connect() {
        // 辺を順に足し、u と v が初めてつながる辺の数を求める
        let (n, m, q) = (20, 40, 50);
        let edges: Vec<(usize, usize)> = (0..m).map(|_| (rng(n) as usize, rng(n) as usize)).collect();
        let qs: Vec<(usize, usize)> = (0..q).map(|_| (rng(n) as usize, rng(n) as usize)).collect();
        let mut d = Dsu::new(n as usize);
        let res = parallel_binary_search(q, m as i64 + 1, -1, |op| match op {
            PbsOp::Init => {
                d = Dsu::new(n as usize);
                true
            }
            PbsOp::Update(t) => {
                d.merge(edges[t].0, edges[t].1);
                true
            }
            PbsOp::Check(i) => d.same(qs[i].0, qs[i].1),
        });
        for (i, &(u, v)) in qs.iter().enumerate() {
            let mut d = Dsu::new(n as usize);
            let mut ans = if u == v { 0 } else { m + 1 };
            for (t, &(a, b)) in edges.iter().enumerate() {
                d.merge(a, b);
                if ans == m + 1 && d.same(u, v) {
                    ans = t + 1;
                }
            }
            assert_eq!(res[i], ans as i64);
        }
    }
}
