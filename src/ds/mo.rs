//! 移植元: https://maspypy.github.io/library/ds/offline_query/mo.hpp
//! https://maspypy.github.io/library/ds/offline_query/rollback_mo.hpp

// region: Mo
/// Mo のアルゴリズムで状態に指示する操作。区間は [l, r)。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MoOp {
    /// 左端に a[i] を足す(l が i へ減る)
    AddLeft(usize),
    /// 右端に a[i] を足す(r が i + 1 へ増える)
    AddRight(usize),
    RemoveLeft(usize),
    RemoveRight(usize),
    /// 今の区間がクエリ q の区間になった
    Query(usize),
}

/// 区間クエリを並べ替え、伸び縮みの合計を $O(N \sqrt Q)$ に抑えて答える。
/// C++ は5つの関数を受け取るが、Rust では同じ状態を書き換えるクロージャを複数持てないので、
/// 1つのクロージャに `MoOp` を渡す。
#[derive(Default)]
pub struct Mo {
    lr: Vec<(usize, usize)>,
}

impl Mo {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, l: usize, r: usize) {
        self.lr.push((l, r));
    }

    /// クエリを処理する順番。
    pub fn order(&self) -> Vec<usize> {
        let lr = &self.lr;
        let q = lr.len();
        if q == 0 {
            return vec![];
        }
        let n = lr.iter().map(|&(l, r)| l.max(r)).max().unwrap().max(1);
        let bs = ((3f64.sqrt() * n as f64 / (2.0 * q as f64).sqrt()) as usize).max(1);
        let mut ord: Vec<usize> = (0..q).collect();
        ord.sort_by_key(|&i| {
            let b = lr[i].0 / bs;
            (b, if b & 1 == 1 { usize::MAX - lr[i].1 } else { lr[i].1 })
        });
        let cost = |a: usize, b: usize| lr[a].0.abs_diff(lr[b].0) + lr[a].1.abs_diff(lr[b].1);
        // 隣り合う数個を入れ替えて少し縮める(ランダムで数パーセント)
        for k in 0..q.saturating_sub(5) {
            if cost(ord[k], ord[k + 2]) + cost(ord[k + 1], ord[k + 3])
                < cost(ord[k], ord[k + 1]) + cost(ord[k + 2], ord[k + 3])
            {
                ord.swap(k + 1, k + 2);
            }
            if cost(ord[k], ord[k + 3]) + cost(ord[k + 1], ord[k + 4])
                < cost(ord[k], ord[k + 1]) + cost(ord[k + 3], ord[k + 4])
            {
                ord.swap(k + 1, k + 3);
            }
        }
        ord
    }

    pub fn calc(&self, mut f: impl FnMut(MoOp)) {
        let (mut l, mut r) = (0, 0);
        for q in self.order() {
            let (ql, qr) = self.lr[q];
            while l > ql {
                l -= 1;
                f(MoOp::AddLeft(l));
            }
            while r < qr {
                f(MoOp::AddRight(r));
                r += 1;
            }
            while l < ql {
                f(MoOp::RemoveLeft(l));
                l += 1;
            }
            while r > qr {
                r -= 1;
                f(MoOp::RemoveRight(r));
            }
            f(MoOp::Query(q));
        }
    }
}
// endregion

// region: RollbackMo
/// ロールバック Mo で状態に指示する操作。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RollbackMoOp {
    AddLeft(usize),
    AddRight(usize),
    /// 空の区間に戻す(O(√Q) 回)
    Reset,
    /// 今の状態を覚える(1段だけ)
    Save,
    /// `Save` した状態に戻す
    Rollback,
    Query(usize),
}

/// 削除ができない(追加と巻き戻しだけできる)状態で区間クエリを答える。$O(N \sqrt Q)$。
#[derive(Default)]
pub struct RollbackMo {
    lr: Vec<(usize, usize)>,
}

impl RollbackMo {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, l: usize, r: usize) {
        self.lr.push((l, r));
    }

    pub fn calc(&self, mut f: impl FnMut(RollbackMoOp)) {
        use RollbackMoOp::*;
        let q = self.lr.len();
        if q == 0 {
            return;
        }
        let n = self.lr.iter().map(|x| x.1).max().unwrap().max(1);
        let b_sz = n.div_ceil(q.isqrt().max(1));
        let mut qid = vec![vec![]; (n - 1) / b_sz + 1];
        for (i, &(l, r)) in self.lr.iter().enumerate() {
            if l / b_sz == r / b_sz {
                // 左右が同じブロックなら直接作る
                f(Save);
                (l..r).for_each(|j| f(AddRight(j)));
                f(Query(i));
                f(Rollback);
            } else {
                qid[l / b_sz].push(i);
            }
        }
        for ids in qid.iter_mut().filter(|v| !v.is_empty()) {
            ids.sort_by_key(|&i| self.lr[i].1);
            let lmax = ids.iter().map(|&i| self.lr[i].0).max().unwrap();
            f(Reset);
            let mut r = lmax;
            for &i in ids.iter() {
                let (ql, qr) = self.lr[i];
                while r < qr {
                    f(AddRight(r));
                    r += 1;
                }
                f(Save);
                (ql..lmax).rev().for_each(|j| f(AddLeft(j)));
                f(Query(i));
                f(Rollback);
            }
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn queries(n: usize, q: usize) -> Vec<(usize, usize)> {
        (0..q)
            .map(|_| {
                let (a, b) = (rng(n as u64 + 1) as usize, rng(n as u64 + 1) as usize);
                (a.min(b), a.max(b))
            })
            .collect()
    }

    #[test]
    fn mo_distinct() {
        for (n, q) in [(1, 1), (10, 30), (100, 200)] {
            let a: Vec<usize> = (0..n).map(|_| rng(10) as usize).collect();
            let qs = queries(n, q);
            let mut mo = Mo::new();
            qs.iter().for_each(|&(l, r)| mo.add(l, r));
            let (mut cnt, mut kinds, mut ans) = (vec![0; 10], 0, vec![0; q]);
            mo.calc(|op| match op {
                MoOp::AddLeft(i) | MoOp::AddRight(i) => {
                    cnt[a[i]] += 1;
                    kinds += (cnt[a[i]] == 1) as usize;
                }
                MoOp::RemoveLeft(i) | MoOp::RemoveRight(i) => {
                    cnt[a[i]] -= 1;
                    kinds -= (cnt[a[i]] == 0) as usize;
                }
                MoOp::Query(j) => ans[j] = kinds,
            });
            for (j, &(l, r)) in qs.iter().enumerate() {
                let mut v = a[l..r].to_vec();
                v.sort();
                v.dedup();
                assert_eq!(ans[j], v.len());
            }
        }
    }

    #[test]
    fn rollback_mo_max() {
        for (n, q) in [(1, 1), (10, 30), (100, 200)] {
            let a: Vec<i64> = (0..n).map(|_| rng(1000) as i64).collect();
            let qs = queries(n, q);
            let mut mo = RollbackMo::new();
            qs.iter().for_each(|&(l, r)| mo.add(l, r));
            let (mut cur, mut saved, mut ans) = (None::<i64>, None::<i64>, vec![None; q]);
            mo.calc(|op| match op {
                RollbackMoOp::AddLeft(i) | RollbackMoOp::AddRight(i) => cur = cur.max(Some(a[i])),
                RollbackMoOp::Reset => cur = None,
                RollbackMoOp::Save => saved = cur,
                RollbackMoOp::Rollback => cur = saved,
                RollbackMoOp::Query(j) => ans[j] = cur,
            });
            for (j, &(l, r)) in qs.iter().enumerate() {
                assert_eq!(ans[j], a[l..r].iter().max().copied());
            }
        }
    }
}
