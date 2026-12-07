//! 移植元: https://maspypy.github.io/library/graph/functional_graph.hpp

use crate::alg::group::Group;
use crate::ds::range_assignment_segtree::monoid_pow;
use crate::graph::base::Graph;
use crate::graph::tree::Tree;

// region: FunctionalGraph
/// 各頂点から出る辺がちょうど1本のグラフ(v -> to[v])を「閉路 + そこへ流れ込む木」に分解する。
/// こちらは分解の結果だけを持つ軽い版。辺に重みを載せて「k 回進んだ先と重みの積」などを
/// 引きたいときは `FunctionalGraphGroup` を使う。
pub struct FunctionalGraph {
    /// 頂点が属する閉路の番号
    pub cycle_id: Vec<usize>,
    /// 閉路に着くまでの回数(閉路上なら 0)
    pub depth: Vec<usize>,
    /// 最初に着く閉路上の頂点
    pub entry: Vec<usize>,
    /// 閉路上の頂点なら、閉路の中での位置
    pub pos: Vec<Option<usize>>,
    /// 閉路ごとの頂点(to の順)
    pub cycles: Vec<Vec<usize>>,
    /// 元の行き先(`jump` が閉路に入る前の道をたどるのに使う)
    pub to: Vec<usize>,
}

impl FunctionalGraph {
    pub fn new(to: &[usize]) -> Self {
        let n = to.len();
        // 0: 未訪問, 1: 今たどっている途中, 2: 確定
        let mut state = vec![0u8; n];
        let (mut cycle_id, mut depth, mut entry, mut pos) = (vec![0; n], vec![0; n], vec![0; n], vec![None; n]);
        let mut cycles: Vec<Vec<usize>> = vec![];
        let mut path = vec![];
        for s in 0..n {
            path.clear();
            let mut v = s;
            while state[v] == 0 {
                state[v] = 1;
                path.push(v);
                v = to[v];
            }
            if state[v] == 1 {
                // 今の道の上に閉路ができた
                let k = path.iter().position(|&x| x == v).unwrap();
                let cyc = path.split_off(k);
                for (i, &x) in cyc.iter().enumerate() {
                    (cycle_id[x], depth[x], entry[x], pos[x], state[x]) = (cycles.len(), 0, x, Some(i), 2);
                }
                cycles.push(cyc);
            }
            for &x in path.iter().rev() {
                let y = to[x];
                (cycle_id[x], depth[x], entry[x], state[x]) = (cycle_id[y], depth[y] + 1, entry[y], 2);
            }
        }
        Self {
            cycle_id,
            depth,
            entry,
            pos,
            cycles,
            to: to.to_vec(),
        }
    }

    /// v から k 回進んだ先。k が `depth[v]` 以上なら閉路の長さで割った余りだけ進むので $O(1)$、
    /// 未満なら 1 歩ずつ進むので $O(depth[v])$(k は $10^{18}$ でもよい)。
    pub fn jump(&self, v: usize, k: usize) -> usize {
        if k < self.depth[v] {
            return (0..k).fold(v, |x, _| self.to[x]);
        }
        let c = &self.cycles[self.cycle_id[v]];
        let p = self.pos[self.entry[v]].unwrap();
        c[((k - self.depth[v]) % c.len() + p) % c.len()]
    }

    /// v が最終的に回り続ける閉路の長さ。
    pub fn cycle_len(&self, v: usize) -> usize {
        self.cycles[self.cycle_id[v]].len()
    }
}
// endregion

// region: FunctionalGraphGroup requires=Tree,Group,MonoidPow
/// 各頂点から辺が1本出るグラフ(v -> to[v])で、辺に群の元を載せたもの。
/// 閉路ごとに辺を1本切って木にし(切った辺の始点をその成分の「根」と呼ぶ)、全体を仮の根 n の下につなぐ。
/// k 回進んだ先と重みの積、a から b へ着く回数、2頂点が合流する時刻などを木の上の計算で求める。
pub struct FunctionalGraphGroup<M: Group> {
    n: usize,
    pub to: Vec<usize>,
    wt: Vec<M::S>,
    /// dp[v] = v からその成分の根までの重みの積
    dp: Vec<M::S>,
    /// 成分の根(閉路上の頂点の1つ)
    pub root: Vec<usize>,
    /// 頂点 n を根とする木。実際の頂点の深さは 1 以上。
    pub tree: Tree<i64>,
}

impl<M: Group> FunctionalGraphGroup<M> {
    /// `wt[v]` は辺 v -> to[v] の重み。
    pub fn new(to: &[usize], wt: Vec<M::S>) -> Self {
        let n = to.len();
        assert_eq!(wt.len(), n);
        // 辺を順に足していき、閉路を閉じる辺の始点をその成分の根にする
        let mut uf = ac_library::Dsu::new(n);
        let mut closing = Vec::new();
        for v in 0..n {
            if uf.same(v, to[v]) {
                closing.push(v);
            } else {
                uf.merge(v, to[v]);
            }
        }
        let mut comp_root = vec![0; n];
        for v in closing {
            comp_root[uf.leader(v)] = v;
        }
        let root: Vec<usize> = (0..n).map(|v| comp_root[uf.leader(v)]).collect();
        let mut g = Graph::<i64, false>::new(n + 1);
        for v in 0..n {
            g.add(if root[v] == v { n } else { to[v] }, v, 0);
        }
        g.build();
        let tree = Tree::new(&g, n);
        let mut dp = vec![M::identity(); n];
        for &v in &tree.order[1..] {
            let p = tree.parent[v].unwrap();
            if p != n {
                dp[v] = M::binary_operation(&wt[v], &dp[p]);
            }
        }
        Self {
            n,
            to: to.to_vec(),
            wt,
            dp,
            root,
            tree,
        }
    }

    #[inline]
    fn op(a: &M::S, b: &M::S) -> M::S {
        M::binary_operation(a, b)
    }

    /// a から何回進むと b に着くか。着かなければ `None`。
    pub fn dist(&self, a: usize, b: usize) -> Option<usize> {
        let t = &self.tree;
        if t.in_subtree(a, b) {
            return Some(t.depth[a] - t.depth[b]);
        }
        // a -> 根 -> (切った辺) -> btm -> b
        let r = self.root[a];
        let btm = self.to[r];
        t.in_subtree(btm, b)
            .then(|| t.depth[a] - t.depth[r] + 1 + t.depth[btm] - t.depth[b])
    }

    /// v から step 回進んだ (頂点, 通った辺の重みの積)。
    pub fn jump(&self, v: usize, step: usize) -> (usize, M::S) {
        let step = step as u64;
        let t = &self.tree;
        let d = t.depth[v] as u64;
        if step <= d - 1 {
            let w = t.la(v, step as usize);
            return (w, Self::op(&self.dp[v], &M::inverse(&self.dp[w])));
        }
        let mut x = self.dp[v].clone();
        let v = self.root[v];
        let step = step - (d - 1);
        let bottom = self.to[v];
        let c = t.depth[bottom] as u64;
        let cyc = Self::op(&self.wt[v], &self.dp[bottom]);
        x = Self::op(&x, &monoid_pow::<M>(&cyc, (step / c) as usize));
        let step = step % c;
        if step == 0 {
            return (v, x);
        }
        let w = t.la(bottom, step as usize - 1);
        x = Self::op(&x, &self.wt[v]);
        x = Self::op(&x, &self.dp[bottom]);
        (w, Self::op(&x, &M::inverse(&self.dp[w])))
    }

    /// `check(着いた頂点, 重みの積)` が true のまま進める最大の回数。$2^{60}$ 回以上進めるなら `None`。
    /// check は回数について単調(一度 false になったら戻らない)で、0 回では true であること。
    pub fn max_jump(&self, check: impl Fn(usize, &M::S) -> bool, v: usize) -> Option<usize> {
        const LIM: u64 = 1 << 60;
        let t = &self.tree;
        let mut v = v;
        let mut prod = M::identity();
        assert!(check(v, &prod));
        let mut ans = 0u64;
        if check(self.root[v], &self.dp[v]) {
            ans += t.depth[v] as u64 - 1;
            prod = self.dp[v].clone();
            v = self.root[v];
            let bottom = self.to[v];
            let c = t.depth[bottom] as u64;
            // 閉路を 2^k 周する重み
            let mut pw = vec![Self::op(&self.wt[v], &self.dp[bottom])];
            for k in 0..63 {
                if !check(v, &Self::op(&prod, &pw[k])) {
                    break;
                }
                if ans + (c << k) >= LIM {
                    return None;
                }
                let last = pw[k].clone();
                pw.push(Self::op(&last, &last));
            }
            for k in (0..pw.len()).rev() {
                let y = Self::op(&prod, &pw[k]);
                if check(v, &y) {
                    ans += c << k;
                    prod = y;
                    if ans >= LIM {
                        return None;
                    }
                }
            }
            let y = Self::op(&prod, &self.wt[v]);
            if !check(bottom, &y) {
                return Some(ans as usize);
            }
            // 切った辺を1歩進む。元のコードはここで回数を足さず、重みも進んだ先の辺のものを掛けている
            ans += 1;
            prod = y;
            v = bottom;
        }
        // v から根へ上る途中で止まる。上へ行くほど false になりやすい
        let ok = |w: usize| check(w, &Self::op(&prod, &Self::op(&self.dp[v], &M::inverse(&self.dp[w]))));
        let mut last = v;
        for (lower, upper) in t.path_decomposition(v, self.root[v], false) {
            if ok(t.order[upper]) {
                last = t.order[upper];
                continue;
            }
            if !ok(t.order[lower]) {
                break;
            }
            let (mut good, mut bad) = (lower, upper);
            while bad + 1 < good {
                let mid = (good + bad) / 2;
                if ok(t.order[mid]) {
                    good = mid;
                } else {
                    bad = mid;
                }
            }
            last = t.order[good];
            break;
        }
        Some(ans as usize + t.depth[v] - t.depth[last])
    }

    /// 全頂点について、step 回進んだ先。
    pub fn jump_all(&self, step: usize) -> Vec<usize> {
        let step = step as u64;
        let (n, t) = (self.n, &self.tree);
        let mut res = vec![usize::MAX; n];
        // query[u] = (w, k): 根から u までの道を k 個さかのぼった頂点が、w の答え
        let mut query: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
        for v in 0..n {
            let d = t.depth[v] as u64;
            let r = self.root[v];
            if d - 1 > step {
                query[v].push((v, step as usize));
            } else {
                let bottom = self.to[r];
                let k = (step - (d - 1)) % t.depth[bottom] as u64;
                if k == 0 {
                    res[v] = r;
                } else {
                    query[bottom].push((v, k as usize - 1));
                }
            }
        }
        // order は親が先に来るので、深さごとに「今の道」を上書きしながらたどれる
        let mut path = vec![0; n + 2];
        for &v in &t.order[1..] {
            let d = t.depth[v];
            path[d] = v;
            for &(w, k) in &query[v] {
                res[w] = path[d - k];
            }
        }
        res
    }

    /// v が閉路上にあるか。
    pub fn in_cycle(&self, v: usize) -> bool {
        self.tree.in_subtree(self.to[self.root[v]], v)
    }

    /// 根 r の成分の閉路を、進む順に(to[r] から始まり r で終わる)。
    pub fn collect_cycle(&self, r: usize) -> Vec<usize> {
        assert_eq!(self.root[r], r);
        let mut cyc = vec![self.to[r]];
        while *cyc.last().unwrap() != r {
            cyc.push(self.to[*cyc.last().unwrap()]);
        }
        cyc
    }

    /// i と j を同時に進めて、はじめて同じ頂点に立つまでの回数。合流しなければ `None`。
    pub fn meet_time(&self, i: usize, j: usize) -> Option<usize> {
        if i == j {
            return Some(0);
        }
        if self.root[i] != self.root[j] {
            return None;
        }
        let t = &self.tree;
        let r = self.root[i];
        let b = self.to[r];
        let n = t.depth[b] - t.depth[r] + 1;
        if (t.depth[i] as i64 - t.depth[j] as i64) % n as i64 != 0 {
            return None;
        }
        if t.depth[i] == t.depth[j] {
            return Some(t.depth[i] - t.depth[t.lca(i, j)]);
        }
        let ti = t.depth[i] - t.depth[t.lca(b, i)];
        let tj = t.depth[j] - t.depth[t.lca(b, j)];
        Some(ti.max(tj))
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
            let n = 1 + rng(12) as usize;
            let to: Vec<usize> = (0..n).map(|_| rng(n as u64) as usize).collect();
            let fg = FunctionalGraph::new(&to);
            for v in 0..n {
                // 2n 回進めば必ず閉路上
                let mut x = v;
                let mut first = None;
                for t in 0..2 * n {
                    if fg.pos[x].is_some() && first.is_none() {
                        first = Some((t, x));
                    }
                    x = to[x];
                }
                let (t, e) = first.unwrap();
                assert_eq!((fg.depth[v], fg.entry[v]), (t, e));
                let c = &fg.cycles[fg.cycle_id[v]];
                // 閉路 = x から戻ってくるまで
                let mut len = 1;
                let mut y = to[x];
                while y != x {
                    y = to[y];
                    len += 1;
                }
                assert_eq!(c.len(), len);
                assert!(c.contains(&e));
            }
            for c in &fg.cycles {
                for i in 0..c.len() {
                    assert_eq!(to[c[i]], c[(i + 1) % c.len()]);
                }
            }
            for v in 0..n {
                assert_eq!(fg.cycle_len(v), fg.cycles[fg.cycle_id[v]].len());
                let mut x = v;
                for k in 0..4 * n {
                    assert_eq!(fg.jump(v, k), x, "{:?} {} {}", to, v, k);
                    x = to[x];
                }
                // 10^18 回は、閉路の長さで割った余りの回数と同じ先に着く
                let big = 1_000_000_000_000_000_000usize;
                let l = fg.cycle_len(v);
                assert_eq!(fg.jump(v, big), fg.jump(v, big - (big / l) * l + l * (n / l + 1)));
            }
        }
    }

    #[test]
    fn group_naive() {
        use ac_library::Additive;
        for _ in 0..400 {
            let n = 1 + rng(10) as usize;
            let to: Vec<usize> = (0..n).map(|_| rng(n as u64) as usize).collect();
            let zero = rng(3) == 0;
            let wt: Vec<i64> = (0..n).map(|_| if zero { 0 } else { rng(4) as i64 }).collect();
            let fg = FunctionalGraphGroup::<Additive<i64>>::new(&to, wt.clone());
            let simple = FunctionalGraph::new(&to);
            let steps = 4 * n as u64 + 3;
            for v in 0..n {
                // 道を素朴にたどる
                let (mut x, mut sum) = (v, 0i64);
                let mut first = vec![None; n];
                for s in 0..=steps {
                    if first[x].is_none() {
                        first[x] = Some(s as usize);
                    }
                    assert_eq!(fg.jump(v, s as usize), (x, sum), "{:?} {} {}", to, v, s);
                    sum += wt[x];
                    x = to[x];
                }
                for b in 0..n {
                    assert_eq!(fg.dist(v, b), first[b]);
                }
                assert_eq!(fg.in_cycle(v), simple.pos[v].is_some());
                let big = 1_000_000_007u64 + rng(100);
                let (w, s) = fg.jump(v, big as usize);
                let cyc = &simple.cycles[simple.cycle_id[v]];
                let csum: i64 = cyc.iter().map(|&u| wt[u]).sum();
                let rest = big - simple.depth[v] as u64;
                let p = simple.pos[simple.entry[v]].unwrap();
                assert_eq!(w, cyc[(p + (rest % cyc.len() as u64) as usize) % cyc.len()]);
                let (_, s_small) = fg.jump(v, (simple.depth[v] as u64 + rest % cyc.len() as u64) as usize);
                assert_eq!(s, s_small + csum * (rest / cyc.len() as u64) as i64);

                // 和が lim 以下のあいだ進める回数
                let lim = rng(30) as i64;
                let (mut x, mut sum, mut cnt) = (v, 0i64, 0u64);
                let mut forever = true;
                for _ in 0..2000 {
                    if sum + wt[x] > lim {
                        forever = false;
                        break;
                    }
                    sum += wt[x];
                    x = to[x];
                    cnt += 1;
                }
                let got = fg.max_jump(|_, s| *s <= lim, v);
                assert_eq!(
                    got,
                    if forever { None } else { Some(cnt as usize) },
                    "{:?} {:?} {} {}",
                    to,
                    wt,
                    v,
                    lim
                );
                for j in 0..n {
                    let (mut a, mut b) = (v, j);
                    let want = (0..=2 * n).find(|_| {
                        let hit = a == b;
                        (a, b) = (to[a], to[b]);
                        hit
                    });
                    assert_eq!(fg.meet_time(v, j), want);
                }
            }
            for step in [0, 1, 2, 5, steps, 1_000_000_000_000] {
                let all = fg.jump_all(step as usize);
                for v in 0..n {
                    assert_eq!(all[v], fg.jump(v, step as usize).0);
                }
            }
            for v in 0..n {
                if fg.root[v] == v {
                    let cyc = fg.collect_cycle(v);
                    assert!(cyc.iter().all(|&u| fg.in_cycle(u)));
                    assert_eq!(cyc.len(), simple.cycles[simple.cycle_id[v]].len());
                }
            }
        }
    }
}
