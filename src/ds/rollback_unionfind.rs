//! 移植元: https://maspypy.github.io/library/ds/unionfind/rollback_unionfind.hpp

use crate::ds::rollback_array::RollbackArray;

// region: RollbackUnionFind requires=RollbackArray
/// 頂点が根か子かを表す。C++ は「負なら根で -サイズ、非負なら親」を1つの int に詰めていた。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UfNode {
    Root { size: usize },
    Child { parent: usize },
}

/// 巻き戻しできる Union-Find。巻き戻しのため経路圧縮はせず、union by size だけで
/// 1回 O(log n)。`time()` で時点を覚え、`rollback(t)` で merge を取り消す。
pub struct RollbackUnionFind {
    dat: RollbackArray<UfNode>,
}

impl RollbackUnionFind {
    pub fn new(n: usize) -> Self {
        RollbackUnionFind {
            dat: RollbackArray::new(vec![UfNode::Root { size: 1 }; n]),
        }
    }

    pub fn leader(&self, mut v: usize) -> usize {
        while let UfNode::Child { parent } = *self.dat.get(v) {
            v = parent;
        }
        v
    }

    pub fn same(&self, a: usize, b: usize) -> bool {
        self.leader(a) == self.leader(b)
    }

    pub fn size(&self, v: usize) -> usize {
        match *self.dat.get(self.leader(v)) {
            UfNode::Root { size } => size,
            UfNode::Child { .. } => unreachable!(),
        }
    }

    /// 連結成分の個数。merge は 2 回書き換える(根と子)ので、成り立った merge の数は time() / 2。
    /// rollback で自動的に戻るので、各時点の成分数を呼ぶ側で数え直さなくてよい。O(1)。
    pub fn count(&self) -> usize {
        self.dat.len() - self.time() / 2
    }

    pub fn time(&self) -> usize {
        self.dat.time()
    }

    pub fn rollback(&mut self, t: usize) {
        self.dat.rollback(t);
    }

    /// 別の成分なら併合して true。
    pub fn merge(&mut self, a: usize, b: usize) -> bool {
        let (mut a, mut b) = (self.leader(a), self.leader(b));
        if a == b {
            return false;
        }
        if self.size(a) < self.size(b) {
            std::mem::swap(&mut a, &mut b);
        }
        let size = self.size(a) + self.size(b);
        self.dat.set(a, UfNode::Root { size });
        self.dat.set(b, UfNode::Child { parent: a });
        true
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use ac_library::Dsu;

    #[test]
    fn matches_dsu_rebuilt_from_history() {
        let mut s = 4711u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % m) as usize
        };
        let n = 30;
        let mut uf = RollbackUnionFind::new(n);
        // (時点, その時点までに merge した辺)
        let mut stack: Vec<(usize, Vec<(usize, usize)>)> = vec![(0, vec![])];
        let mut edges: Vec<(usize, usize)> = vec![];
        for _ in 0..500 {
            match next(6) {
                0 if stack.len() > 1 => {
                    let (t, es) = stack.swap_remove(next(stack.len() as u64));
                    stack.retain(|(u, _)| *u <= t);
                    uf.rollback(t);
                    edges = es;
                }
                1 => stack.push((uf.time(), edges.clone())),
                _ => {
                    let (a, b) = (next(n as u64), next(n as u64));
                    uf.merge(a, b);
                    edges.push((a, b));
                }
            }
            let mut d = Dsu::new(n);
            edges.iter().for_each(|&(a, b)| {
                d.merge(a, b);
            });
            for _ in 0..20 {
                let (a, b) = (next(n as u64), next(n as u64));
                assert_eq!(uf.same(a, b), d.same(a, b));
                assert_eq!(uf.size(a), d.size(a));
                assert_eq!(uf.count(), d.groups().len());
            }
        }
    }
}
