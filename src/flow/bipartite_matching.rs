//! 移植元: https://maspypy.github.io/library/flow/bipartite_matching.hpp

use std::collections::VecDeque;

// region: BipartiteMatching
/// 二部グラフの最大マッチング(Hopcroft-Karp)。O(M √N)。
/// 左 0..nl、右 0..nr を別々に番号付けし、辺 (左, 右) を渡す(C++ は1つのグラフを2色に塗っていた)。
/// 最小頂点被覆と最大独立集合も König の定理で求める。
pub struct BipartiteMatching {
    /// 左 l の相手(右の番号)
    pub match_l: Vec<Option<usize>>,
    /// 右 r の相手(左の番号)
    pub match_r: Vec<Option<usize>>,
    adj: Vec<Vec<usize>>,
    dist: Vec<usize>,
}

impl BipartiteMatching {
    pub fn new(nl: usize, nr: usize, edges: &[(usize, usize)]) -> Self {
        let mut adj = vec![vec![]; nl];
        for &(l, r) in edges {
            assert!(l < nl && r < nr);
            adj[l].push(r);
        }
        let mut s = Self {
            match_l: vec![None; nl],
            match_r: vec![None; nr],
            adj,
            dist: vec![],
        };
        while s.bfs() {
            let mut it = vec![0; nl];
            for l in 0..nl {
                if s.match_l[l].is_none() {
                    s.dfs(l, &mut it);
                }
            }
        }
        s
    }

    /// 空いている左から交互路の層を作る。空いている右に届けば true。
    fn bfs(&mut self) -> bool {
        let nl = self.adj.len();
        self.dist = vec![usize::MAX; nl];
        let mut que: VecDeque<usize> = (0..nl).filter(|&l| self.match_l[l].is_none()).collect();
        que.iter().for_each(|&l| self.dist[l] = 0);
        let mut found = false;
        while let Some(l) = que.pop_front() {
            for &r in &self.adj[l] {
                match self.match_r[r] {
                    None => found = true,
                    Some(w) if self.dist[w] == usize::MAX => {
                        self.dist[w] = self.dist[l] + 1;
                        que.push_back(w);
                    }
                    _ => {}
                }
            }
        }
        found
    }

    // ponytail: 再帰の深さは増加路の長さ(最悪 N)。巨大な N でスタックが足りなければ非再帰に
    fn dfs(&mut self, l: usize, it: &mut [usize]) -> bool {
        while it[l] < self.adj[l].len() {
            let r = self.adj[l][it[l]];
            it[l] += 1;
            let ok = match self.match_r[r] {
                None => true,
                Some(w) => self.dist[w] == self.dist[l] + 1 && self.dfs(w, it),
            };
            if ok {
                self.match_l[l] = Some(r);
                self.match_r[r] = Some(l);
                return true;
            }
        }
        self.dist[l] = usize::MAX;
        false
    }

    pub fn size(&self) -> usize {
        self.match_l.iter().flatten().count()
    }

    /// (左, 右) の組
    pub fn pairs(&self) -> Vec<(usize, usize)> {
        self.match_l
            .iter()
            .enumerate()
            .filter_map(|(l, r)| r.map(|r| (l, r)))
            .collect()
    }

    /// 最小頂点被覆 (左の頂点, 右の頂点)。大きさはマッチングと同じ。
    pub fn vertex_cover(&self) -> (Vec<usize>, Vec<usize>) {
        // 空いている左から交互路で届く頂点を Z とすると、被覆 = (左 \ Z) ∪ (右 ∩ Z)
        let (nl, nr) = (self.adj.len(), self.match_r.len());
        let mut zl = vec![false; nl];
        let mut zr = vec![false; nr];
        let mut st: Vec<usize> = (0..nl).filter(|&l| self.match_l[l].is_none()).collect();
        st.iter().for_each(|&l| zl[l] = true);
        while let Some(l) = st.pop() {
            for &r in &self.adj[l] {
                if !zr[r] {
                    zr[r] = true;
                    if let Some(w) = self.match_r[r] {
                        if !zl[w] {
                            zl[w] = true;
                            st.push(w);
                        }
                    }
                }
            }
        }
        (
            (0..nl).filter(|&l| !zl[l]).collect(),
            (0..nr).filter(|&r| zr[r]).collect(),
        )
    }

    /// 最大独立集合 (左, 右)。頂点被覆の補集合。
    pub fn independent_set(&self) -> (Vec<usize>, Vec<usize>) {
        let (cl, cr) = self.vertex_cover();
        let (nl, nr) = (self.adj.len(), self.match_r.len());
        let mut inl = vec![true; nl];
        let mut inr = vec![true; nr];
        cl.iter().for_each(|&l| inl[l] = false);
        cr.iter().for_each(|&r| inr[r] = false);
        (
            (0..nl).filter(|&l| inl[l]).collect(),
            (0..nr).filter(|&r| inr[r]).collect(),
        )
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    #[test]
    fn naive() {
        for _ in 0..300 {
            let (nl, nr) = (1 + rng(6) as usize, 1 + rng(6) as usize);
            let es: Vec<(usize, usize)> = (0..rng(15))
                .map(|_| (rng(nl as u64) as usize, rng(nr as u64) as usize))
                .collect();
            let bm = BipartiteMatching::new(nl, nr, &es);
            // 全探索: 辺の部分集合でマッチングの最大
            let m = es.len();
            let best = (0..1u32 << m)
                .filter(|&mask| {
                    let (mut ul, mut ur) = (0u32, 0u32);
                    (0..m).filter(|&i| mask & (1 << i) != 0).all(|i| {
                        let (l, r) = es[i];
                        let ok = ul & (1 << l) == 0 && ur & (1 << r) == 0;
                        ul |= 1 << l;
                        ur |= 1 << r;
                        ok
                    })
                })
                .map(|mask| mask.count_ones() as usize)
                .max()
                .unwrap();
            assert_eq!(bm.size(), best);
            for (l, r) in bm.pairs() {
                assert!(es.contains(&(l, r)));
            }
            let (cl, cr) = bm.vertex_cover();
            assert_eq!(cl.len() + cr.len(), best);
            assert!(es.iter().all(|&(l, r)| cl.contains(&l) || cr.contains(&r)));
            let (il, ir) = bm.independent_set();
            assert_eq!(il.len() + ir.len(), nl + nr - best);
            assert!(es.iter().all(|&(l, r)| !(il.contains(&l) && ir.contains(&r))));
        }
    }
}
