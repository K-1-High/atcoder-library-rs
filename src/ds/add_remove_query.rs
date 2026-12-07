//! 移植元: https://maspypy.github.io/library/ds/offline_query/add_remove_query.hpp

use std::collections::BTreeMap;

// region: AddRemoveQuery
/// 「時刻 t に x を追加」「時刻 t に x を削除」の列を、「時刻 [l, r) に x がある」の列に直す。
/// 同じ x が同時に複数あってもよい(追加と削除を時刻順に対応させる)。
/// オフライン動的連結性などで、セグ木の区間に要素を載せる前処理に使う。
pub struct AddRemoveQuery<X: Ord> {
    add: BTreeMap<X, Vec<usize>>,
    rm: BTreeMap<X, Vec<usize>>,
}

impl<X: Ord> Default for AddRemoveQuery<X> {
    fn default() -> Self {
        Self {
            add: BTreeMap::new(),
            rm: BTreeMap::new(),
        }
    }
}

impl<X: Ord + Clone> AddRemoveQuery<X> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, time: usize, x: X) {
        self.add.entry(x).or_default().push(time);
    }

    pub fn remove(&mut self, time: usize, x: X) {
        self.rm.entry(x).or_default().push(time);
    }

    /// `end` は全クエリが終わった時刻。最後まで残ったものは [l, end)。長さ 0 の区間は除く。
    pub fn calc(mut self, end: usize) -> Vec<(usize, usize, X)> {
        let mut out = vec![];
        for (x, mut a) in self.add {
            let mut b = self.rm.remove(&x).unwrap_or_default();
            assert!(b.len() <= a.len(), "追加より削除が多い");
            b.resize(a.len(), end);
            a.sort_unstable();
            b.sort_unstable();
            for (l, r) in a.into_iter().zip(b) {
                assert!(l <= r, "追加より前に削除している");
                if l < r {
                    out.push((l, r, x.clone()));
                }
            }
        }
        assert!(self.rm.is_empty(), "追加していないものを削除している");
        out
    }
}
/// `AddRemoveQuery` の、同じ x が同時に2つ以上は存在せず、クエリが時刻順に来る場合の版。
/// 追加と削除をその場で対応させるので、並べ替えが要らない。
pub struct AddRemoveQueryMonotone<X: Ord> {
    alive: BTreeMap<X, usize>,
    dat: Vec<(usize, usize, X)>,
}

impl<X: Ord> Default for AddRemoveQueryMonotone<X> {
    fn default() -> Self {
        Self {
            alive: BTreeMap::new(),
            dat: Vec::new(),
        }
    }
}

impl<X: Ord + Clone> AddRemoveQueryMonotone<X> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, time: usize, x: X) {
        let old = self.alive.insert(x, time);
        assert!(old.is_none(), "すでにあるものを追加している");
    }

    pub fn remove(&mut self, time: usize, x: X) {
        let t = self.alive.remove(&x).expect("追加していないものを削除している");
        if t < time {
            self.dat.push((t, time, x));
        }
    }

    /// `end` は全クエリが終わった時刻。
    pub fn calc(mut self, end: usize) -> Vec<(usize, usize, X)> {
        for (x, t) in self.alive {
            if t < end {
                self.dat.push((t, end, x));
            }
        }
        self.dat
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn monotone() {
        for _ in 0..200 {
            let (mut q, mut q2) = (AddRemoveQueryMonotone::new(), AddRemoveQuery::new());
            let mut alive = [false; 4];
            for t in 0..30 {
                let x = rng(4) as usize;
                if alive[x] {
                    q.remove(t, x);
                    q2.remove(t, x);
                } else {
                    q.add(t, x);
                    q2.add(t, x);
                }
                alive[x] = !alive[x];
                if rng(3) == 0 && !alive[(x + 1) % 4] {
                    // 同じ時刻に追加してすぐ消す(長さ 0 の区間は出ない)
                    q.add(t, (x + 1) % 4);
                    q.remove(t, (x + 1) % 4);
                }
            }
            let (mut a, mut b) = (q.calc(30), q2.calc(30));
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b);
        }
    }

    #[test]
    fn naive() {
        for _ in 0..100 {
            let mut q = AddRemoveQuery::new();
            let mut cnt = [0usize; 4];
            let mut hist = vec![];
            let end = 30;
            for t in 0..end {
                let x = rng(4) as usize;
                if cnt[x] > 0 && rng(2) == 0 {
                    q.remove(t, x);
                    cnt[x] -= 1;
                } else {
                    q.add(t, x);
                    cnt[x] += 1;
                }
                hist.push(cnt);
            }
            let iv = q.calc(end);
            // 時刻 t の直後の個数 = [l, r) が t を含む(l <= t < r)区間の数
            for t in 0..end {
                for x in 0..4 {
                    let c = iv.iter().filter(|&&(l, r, y)| y == x && l <= t && t < r).count();
                    assert_eq!(c, hist[t][x]);
                }
            }
        }
    }
}
