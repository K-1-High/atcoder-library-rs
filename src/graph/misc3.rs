//! 移植元: https://maspypy.github.io/library/graph/reverse_graph.hpp
//! ほか vs_to_es.hpp, bracket_graph.hpp, find_C4.hpp, find_odd_cycle.hpp, find_even_cycle.hpp,
//! find_nontransitive_triple.hpp, find_path_through_specified.hpp, find_vertex_cover.hpp,
//! degree_sequence.hpp, decompose_complete.hpp

use crate::graph::base::Graph;
use crate::nt::algebra::Gf2;
use crate::random::rng_64;
use ac_library::SccGraph;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;

// region: GraphUtil requires=Graph
/// 有向グラフの辺の向きを全部逆にする。辺の `id` は元のまま。
pub fn reverse_graph<T: Copy>(g: &Graph<T, true>) -> Graph<T, true> {
    let mut h = Graph::new(g.n());
    for e in g.edges() {
        h.add_with_id(e.to, e.frm, e.cost, e.id);
    }
    h.build();
    h
}

/// (frm, to) から辺の `id` を引く表。無向なら (小さいほう, 大きいほう) で引く。多重辺は最後のものが残る。
pub fn edge_id_map<T: Copy, const D: bool>(g: &Graph<T, D>) -> FxHashMap<(usize, usize), usize> {
    let mut mp = FxHashMap::default();
    for e in g.edges() {
        let k = if !D && e.frm > e.to {
            (e.to, e.frm)
        } else {
            (e.frm, e.to)
        };
        mp.insert(k, e.id);
    }
    mp
}

/// 頂点列 `vs` を、隣り合う頂点を結ぶ辺の番号(`edges()` の添字)の列にする。
/// `allow_use_twice` でなければ、多重辺は 1 本ずつ別のものを使う。
pub fn vs_to_es<T: Copy, const D: bool>(g: &Graph<T, D>, vs: &[usize], allow_use_twice: bool) -> Vec<usize> {
    assert!(!vs.is_empty());
    let key = |a: usize, b: usize| if !D && a > b { (b, a) } else { (a, b) };
    let mut mp: FxHashMap<(usize, usize), usize> = FxHashMap::default();
    let mut nxt = vec![usize::MAX; g.m()];
    for (eid, e) in g.edges().iter().enumerate() {
        if let Some(x) = mp.insert(key(e.frm, e.to), eid) {
            nxt[eid] = x;
        }
    }
    vs.windows(2)
        .map(|w| {
            let k = key(w[0], w[1]);
            let eid = *mp.get(&k).expect("辺が無い");
            if !allow_use_twice {
                if nxt[eid] == usize::MAX {
                    mp.remove(&k);
                } else {
                    mp.insert(k, nxt[eid]);
                }
            }
            eid
        })
        .collect()
}
// endregion

// region: BracketGraph requires=Graph
/// 正しい括弧列を木にする。頂点 0 が全体を表す根で、i 番目の開き括弧が頂点 i + 1。
/// 戻り値は (親から子への有向の木, 各頂点が表す区間 [l, r))。
pub fn bracket_graph(s: &[impl Copy + Into<char>]) -> (Graph<i64, true>, Vec<(usize, usize)>) {
    let n = s.len() / 2;
    let mut g = Graph::new(n + 1);
    let mut lr = vec![(0, 0); n + 1];
    lr[0] = (0, s.len());
    let mut par = vec![0; n + 1];
    let (mut now, mut nxt) = (0, 1);
    for (i, &c) in s.iter().enumerate() {
        let c: char = c.into();
        if c == '(' {
            g.add(now, nxt, 1);
            par[nxt] = now;
            lr[nxt].0 = i;
            now = nxt;
            nxt += 1;
        } else {
            assert!(c == ')' && now != 0);
            lr[now].1 = i + 1;
            now = par[now];
        }
    }
    assert!(now == 0);
    g.build();
    (g, lr)
}
// endregion

// region: FindSpecialCycle requires=Graph
/// 単純無向グラフから長さ 4 の閉路 a-b-c-d-a を 1 つ探す。O(M sqrt M)。
pub fn find_c4<T: Copy>(g: &Graph<T, false>) -> Option<(usize, usize, usize, usize)> {
    let n = g.n();
    let deg = g.deg_array();
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by_key(|&v| std::cmp::Reverse(deg[v]));
    let mut rk = vec![0; n];
    for (i, &v) in ord.iter().enumerate() {
        rk[v] = i;
    }
    // 行き先を降順に並べる
    let mut to: Vec<Vec<usize>> = vec![vec![]; n];
    for e in g.edges() {
        let (a, b) = (rk[e.frm], rk[e.to]);
        to[a].push(b);
        to[b].push(a);
    }
    for t in &mut to {
        t.sort_unstable_by(|a, b| b.cmp(a));
    }
    let mut par = vec![usize::MAX; n];
    for a in 0..n {
        let ta = std::mem::take(&mut to[a]);
        for &b in &ta {
            to[b].pop();
        }
        for &b in &ta {
            for &c in &to[b] {
                if par[c] != usize::MAX {
                    return Some((ord[a], ord[b], ord[c], ord[par[c]]));
                }
                par[c] = b;
            }
        }
        for &b in &ta {
            for &c in &to[b] {
                par[c] = usize::MAX;
            }
        }
    }
    None
}

/// 奇数長の閉路を 1 つ探す(有向・無向どちらでも)。戻り値は (頂点列, 辺の列)で、
/// 頂点列は始点に戻るところまで入る(長さが辺の列より 1 長い)。
pub fn find_odd_cycle<T: Copy, const D: bool>(g: &Graph<T, D>) -> Option<(Vec<usize>, Vec<usize>)> {
    let n = g.n();
    let mut comp = vec![0; n];
    if D {
        let mut scc = SccGraph::new(n);
        for e in g.edges() {
            scc.add_edge(e.frm, e.to);
        }
        for (i, grp) in scc.scc().iter().enumerate() {
            for &v in grp {
                comp[v] = i;
            }
        }
    }
    let mut dist = vec![usize::MAX; 2 * n];
    let mut par = vec![usize::MAX; 2 * n];
    let mut que = VecDeque::new();
    for root in 0..n {
        if dist[2 * root] != usize::MAX || dist[2 * root + 1] != usize::MAX {
            continue;
        }
        dist[2 * root] = 0;
        que.push_back(2 * root);
        while let Some(v) = que.pop_front() {
            let (a, b) = (v / 2, v % 2);
            for e in &g[a] {
                if comp[e.frm] != comp[e.to] {
                    continue;
                }
                let w = 2 * e.to + (b ^ 1);
                if dist[w] == usize::MAX {
                    dist[w] = dist[v] + 1;
                    par[w] = e.id;
                    que.push_back(w);
                }
            }
        }
        if dist[2 * root + 1] == usize::MAX {
            continue;
        }
        // root から root へ戻る奇数長の歩道ができた。そこから閉路を切り出す
        let (mut vs, mut es) = (vec![root], vec![]);
        let mut v = 2 * root + 1;
        while par[v] != usize::MAX {
            let e = &g.edges()[par[v]];
            es.push(par[v]);
            v = 2 * (e.frm + e.to) + 1 - v;
            vs.push(v / 2);
        }
        vs.reverse();
        es.reverse();
        let mut used = vec![usize::MAX; n];
        for (i, &x) in vs.iter().enumerate() {
            if used[x] == usize::MAX {
                used[x] = i;
                continue;
            }
            let (l, r) = (used[x], i);
            let mut cyc: Vec<usize> = vs[l..r].to_vec();
            cyc.push(vs[l]);
            return Some((cyc, es[l..r].to_vec()));
        }
        unreachable!();
    }
    None
}

/// 無向グラフから偶数長の閉路を 1 つ探す。戻り値は `find_odd_cycle` と同じ形。O(N + M)。
/// DFS 木の後退辺ごとに閉路を作り、偶数長ならそれを、辺を共有する奇数長の閉路 2 つがあればその対称差を返す。
pub fn find_even_cycle<T: Copy>(g: &Graph<T, false>) -> Option<(Vec<usize>, Vec<usize>)> {
    let (n, m) = (g.n(), g.m());
    let mut cyc: Vec<Vec<usize>> = vec![];
    let mut in_cycle = vec![usize::MAX; m];
    let mut used = vec![false; m];
    let mut vis = vec![false; n];
    let mut found: Option<(usize, usize)> = None;
    'outer: for root in 0..n {
        if vis[root] {
            continue;
        }
        vis[root] = true;
        let mut path_v = vec![root];
        let mut path_e: Vec<usize> = vec![];
        let mut st = vec![(root, 0usize)];
        while let Some(top) = st.last_mut() {
            let v = top.0;
            if top.1 == g[v].len() {
                st.pop();
                if !st.is_empty() {
                    path_v.pop();
                    path_e.pop();
                }
                continue;
            }
            let e = g[v][top.1];
            top.1 += 1;
            if used[e.id] {
                continue;
            }
            used[e.id] = true;
            if !vis[e.to] {
                vis[e.to] = true;
                path_v.push(e.to);
                path_e.push(e.id);
                st.push((e.to, 0));
                continue;
            }
            let mut eid = vec![e.id];
            let mut p = path_v.len() - 1;
            while path_v[p] != e.to {
                p -= 1;
                eid.push(path_e[p]);
            }
            let k = cyc.len();
            if eid.len() % 2 == 0 {
                cyc.push(eid);
                found = Some((k, k));
                break 'outer;
            }
            for &i in &eid {
                if in_cycle[i] != usize::MAX {
                    found = Some((k, in_cycle[i]));
                    break;
                }
                in_cycle[i] = k;
            }
            cyc.push(eid);
            if found.is_some() {
                break 'outer;
            }
        }
    }
    let (a, b) = found?;
    let es: Vec<usize> = if a == b {
        cyc[a].clone()
    } else {
        let mut cnt = vec![false; m];
        for &e in cyc[a].iter().chain(&cyc[b]) {
            cnt[e] ^= true;
        }
        (0..m).filter(|&i| cnt[i]).collect()
    };
    let mut v_to_e = vec![(usize::MAX, usize::MAX); n];
    for &e in &es {
        for v in [g.edges()[e].frm, g.edges()[e].to] {
            if v_to_e[v].0 == usize::MAX {
                v_to_e[v].0 = e;
            } else {
                v_to_e[v].1 = e;
            }
        }
    }
    let v0 = g.edges()[es[0]].frm;
    let mut vs = vec![v0];
    let mut res = vec![v_to_e[v0].0];
    loop {
        let e = *res.last().unwrap();
        let (a, b) = (g.edges()[e].frm, g.edges()[e].to);
        let b = if *vs.last().unwrap() == a { b } else { a };
        vs.push(b);
        if b == v0 {
            break;
        }
        res.push(v_to_e[b].0 + v_to_e[b].1 - e);
    }
    Some((vs, res))
}

/// 辺 ab, bc はあるが辺 ac は無い 3 頂点 (a, b, c) を探す。
/// 無いのは、どの連結成分も完全グラフのときだけ。O(N + M)。
pub fn find_nontransitive_triple<T: Copy>(g: &Graph<T, false>) -> Option<(usize, usize, usize)> {
    let n = g.n();
    let mut done = vec![0u8; n];
    for root in 0..n {
        if done[root] != 0 {
            continue;
        }
        let mut que = vec![root];
        let mut p = 0;
        while p < que.len() {
            let v = que[p];
            p += 1;
            done[v] = 2;
            let mut s = 0;
            for e in &g[v] {
                if done[e.to] == 0 {
                    done[e.to] = 1;
                    que.push(e.to);
                } else if done[e.to] == 2 {
                    s += 1;
                }
            }
            // これまでに取り出した頂点は完全グラフ。v がその全部と隣り合うなら続ける
            if s == p - 1 {
                continue;
            }
            for e in &g[v] {
                done[e.to] = 0;
            }
            let (mut a, mut b) = (usize::MAX, usize::MAX);
            for &x in &que[..p - 1] {
                if done[x] == 2 {
                    a = x;
                }
                if done[x] == 0 {
                    b = x;
                }
            }
            return Some((a, b, v));
        }
    }
    None
}
// endregion

// region: FindPathThroughSpecified requires=Graph,Gf2,Rng
/// 無向グラフで、s から t への単純な道のうち `need` の頂点を全部通るものの最小の長さ(辺数)と、
/// その 1 歩目の頂点を返す。乱数の重みを使うモンテカルロ法(誤って `None` を返す確率はごく小さい)。
/// O(2^K (N + M) L)。K = `need` の大きさ、L = 答えの長さ。`need` に s, t は入れない。
pub fn find_path_through_specified<T: Copy>(
    g: &Graph<T, false>,
    s: usize,
    t: usize,
    need: &[usize],
) -> Option<(usize, usize)> {
    type F = Gf2<64>;
    let n = g.n();
    assert!(s < n && t < n);
    let mut edges: Vec<(usize, usize, F)> = vec![];
    let (mut ss, mut ts) = (vec![], vec![]);
    for e in g.edges() {
        let (a, b) = (e.frm, e.to);
        if (a == s && b == t) || (a == t && b == s) {
            if need.is_empty() {
                return Some((1, t));
            }
            continue;
        }
        if a == s || b == s {
            ss.push(a ^ b ^ s);
        }
        if a == t || b == t {
            ts.push(a ^ b ^ t);
        }
        if a != s && a != t && b != s && b != t {
            let x = F::new(rng_64());
            edges.push((a, b, x));
            edges.push((b, a, x));
        }
    }
    let k = need.len();
    let mut get = vec![0usize; n];
    for (i, &v) in need.iter().enumerate() {
        get[v] = 1 << i;
    }
    let m = edges.len();
    let zero = F::new(0);
    let mut dp_e = vec![vec![zero; m]; 1 << k];
    let mut dp_v = vec![vec![zero; n]; 1 << k];
    for &v in &ts {
        dp_v[get[v]][v] = F::new(rng_64() | 1);
    }
    for len in 1..n {
        for &v in &ss {
            if dp_v[(1 << k) - 1][v] != zero {
                return Some((1 + len, v));
            }
        }
        let mut ndp_e = vec![vec![zero; m]; 1 << k];
        let mut ndp_v = vec![vec![zero; n]; 1 << k];
        for mask in 0..1usize << k {
            for (i, &(a, b, c)) in edges.iter().enumerate() {
                let nm = mask | get[b];
                if get[b] != 0 && mask == nm {
                    continue;
                }
                // 来た辺をすぐ戻る分を引く(標数 2 なので足す)
                let x = (dp_v[mask][a] + dp_e[mask][i ^ 1]) * c;
                ndp_e[nm][i] = ndp_e[nm][i] + x;
                ndp_v[nm][b] = ndp_v[nm][b] + x;
            }
        }
        dp_v = ndp_v;
        dp_e = ndp_e;
    }
    None
}
// endregion

// region: FindVertexCover requires=Graph
/// 大きさ k 以下の頂点被覆があれば 1 つ返す。次数最大の頂点で分岐する探索で、N k 1.618^k くらい。
pub fn find_vertex_cover<T: Copy, const D: bool>(g: &Graph<T, D>, k: usize) -> Option<Vec<usize>> {
    struct St {
        n: usize,
        k: usize,
        adj: Vec<Vec<bool>>,
        deg: Vec<usize>,
        used: Vec<bool>,
        s: Vec<usize>,
        m: usize,
        end: bool,
    }
    impl St {
        fn on(&mut self, v: usize) {
            self.m -= self.deg[v];
            for w in 0..self.n {
                if !self.used[w] && self.adj[v][w] {
                    self.deg[v] -= 1;
                    self.deg[w] -= 1;
                }
            }
            self.used[v] = true;
            self.s.push(v);
        }
        fn off(&mut self, v: usize) {
            self.s.pop();
            self.used[v] = false;
            for w in 0..self.n {
                if !self.used[w] && self.adj[v][w] {
                    self.deg[v] += 1;
                    self.deg[w] += 1;
                }
            }
            self.m += self.deg[v];
        }
        fn dfs(&mut self) {
            let c = (0..self.n)
                .max_by_key(|&v| (self.deg[v], std::cmp::Reverse(v)))
                .unwrap();
            if self.deg[c] * (self.k - self.s.len()) < self.m {
                return;
            }
            if self.deg[c] == 0 {
                self.end = true;
                return;
            }
            if self.s.len() == self.k {
                return;
            }
            // c を使う
            self.on(c);
            self.dfs();
            if self.end {
                return;
            }
            self.off(c);
            // c を使わないなら隣を全部使う。次数 1 なら c を使うほうが損をしない
            if self.deg[c] == 1 || self.s.len() + self.deg[c] > self.k {
                return;
            }
            let base = self.s.len();
            for v in 0..self.n {
                if self.adj[v][c] && !self.used[v] {
                    self.on(v);
                }
            }
            self.dfs();
            if self.end {
                return;
            }
            while self.s.len() > base {
                let v = *self.s.last().unwrap();
                self.off(v);
            }
        }
    }
    let n = g.n();
    let mut adj = vec![vec![false; n]; n];
    for e in g.edges() {
        assert!(e.frm != e.to);
        adj[e.frm][e.to] = true;
        adj[e.to][e.frm] = true;
    }
    let deg: Vec<usize> = adj.iter().map(|r| r.iter().filter(|&&b| b).count()).collect();
    let m = deg.iter().sum::<usize>() / 2;
    if m == 0 {
        return Some(vec![]);
    }
    let mut st = St {
        n,
        k,
        adj,
        deg,
        used: vec![false; n],
        s: vec![],
        m,
        end: false,
    };
    st.dfs();
    st.end.then_some(st.s)
}
// endregion

// region: DegreeSequence
/// 次数列を持つ単純グラフがあるか(Erdős–Gallai の定理)。O(N)。
pub fn check_degree_sequence(deg: &[usize]) -> bool {
    let n = deg.len();
    if n == 0 {
        return true;
    }
    let mut freq = vec![0usize; n];
    let mut sm = 0;
    for &d in deg {
        if d >= n {
            return false;
        }
        freq[d] += 1;
        sm += d;
    }
    if sm & 1 == 1 {
        return false;
    }
    let mut sorted = Vec::with_capacity(n);
    for x in (0..n).rev() {
        sorted.extend(std::iter::repeat_n(x as i64, freq[x]));
    }
    let mut s = vec![0i64; n + 1];
    for i in 0..n {
        s[i + 1] = s[i] + sorted[i];
    }
    // m = 次数が k 以上の頂点の数
    let mut m = 0usize;
    for k in (0..=n).rev() {
        while m < n && sorted[m] >= k as i64 {
            m += 1;
        }
        let k64 = k as i64;
        let rhs = k64 * (k64 - 1)
            + if m < k {
                s[n] - s[k]
            } else {
                (m - k) as i64 * k64 + s[n] - s[m]
            };
        if s[k] > rhs {
            return false;
        }
    }
    true
}

/// 次数列を持つ単純グラフの辺の一覧を 1 つ作る。無ければ `None`。O(N + M)。
pub fn construct_from_degree_sequence(deg: &[usize]) -> Option<Vec<(usize, usize)>> {
    if !check_degree_sequence(deg) {
        return None;
    }
    let n = deg.len();
    // 次数の昇順に並べる
    let mut cnt = vec![0usize; n + 1];
    for &d in deg {
        cnt[d] += 1;
    }
    let mut start = vec![0usize; n + 1];
    for x in 0..n {
        start[x + 1] = start[x] + cnt[x];
    }
    let (mut d_arr, mut v_arr) = (vec![0usize; n], vec![0usize; n]);
    for v in 0..n {
        let p = start[deg[v]];
        start[deg[v]] += 1;
        d_arr[p] = deg[v];
        v_arr[p] = v;
    }
    let mut ans = vec![];
    let mut tmp: Vec<(usize, usize)> = vec![];
    for idx in (0..n).rev() {
        let v = v_arr[idx];
        let mut need = d_arr[idx];
        cnt[d_arr[idx]] -= 1;
        d_arr[idx] = 0;
        // 次数の大きいほうから need 個とつなぐ。同じ次数の塊は左から取ると昇順が保たれる
        let mut p = idx;
        while need > 0 {
            let d = d_arr[p - 1];
            let l = p - cnt[d];
            let m = need.min(cnt[d]);
            for i in l..l + m {
                ans.push((v_arr[i], v));
                d_arr[i] -= 1;
            }
            tmp.push((d, m));
            need -= m;
            p = l;
        }
        for &(d, m) in &tmp {
            cnt[d] -= m;
            cnt[d - 1] += m;
        }
        tmp.clear();
    }
    Some(ans)
}

/// 次数列を持つ木の辺の一覧を 1 つ作る。無ければ `None`。
pub fn construct_from_degree_sequence_tree(deg: &[usize]) -> Option<Vec<(usize, usize)>> {
    let n = deg.len();
    if n == 0 || deg.iter().sum::<usize>() != 2 * n - 2 {
        return None;
    }
    if n == 1 {
        return Some(vec![]);
    }
    if deg.contains(&0) {
        return None;
    }
    let mut deg = deg.to_vec();
    let (mut x, mut y): (Vec<usize>, Vec<usize>) = (0..n).partition(|&v| deg[v] == 1);
    let mut es = vec![];
    for step in 0..n - 1 {
        while y.last().is_some_and(|&v| deg[v] <= 1) {
            x.push(y.pop().unwrap());
        }
        while x.last().is_some_and(|&v| deg[v] != 1) {
            x.pop();
        }
        let v = x.pop().unwrap();
        while x.last().is_some_and(|&v| deg[v] != 1) {
            x.pop();
        }
        if step == n - 2 {
            es.push((v, x.pop().unwrap()));
        } else {
            let w = y.pop().unwrap();
            es.push((v, w));
            deg[w] -= 1;
            y.push(w);
        }
    }
    Some(es)
}
// endregion

// region: DecomposeComplete
/// 偶数頂点の完全グラフ K_n のハミルトン路への分解から、k 本を返す(k <= n / 2)。
pub fn complete_to_paths(n: usize, k: usize) -> Vec<Vec<usize>> {
    assert!(n % 2 == 0 && k <= n / 2);
    (0..k)
        .map(|k| {
            (0..n)
                .map(|i| {
                    let x = k as i64
                        + if i & 1 == 1 {
                            (i as i64 + 1) / 2
                        } else {
                            -(i as i64 / 2)
                        };
                    x.rem_euclid(n as i64) as usize
                })
                .collect()
        })
        .collect()
}

/// 奇数頂点の完全グラフ K_n のハミルトン閉路への分解から、k 本を返す(k <= (n - 1) / 2)。
/// 各閉路は頂点列(最後から最初へ戻る)。
pub fn complete_to_cycles(n: usize, k: usize) -> Vec<Vec<usize>> {
    assert!(n % 2 == 1 && k <= (n - 1) / 2);
    let mut paths = complete_to_paths(n - 1, k);
    for p in &mut paths {
        p.push(n - 1);
    }
    paths
}

/// 偶数頂点の完全グラフ K_n を n - 1 個の完全マッチングに分解する(辺彩色)。
/// 総当たり戦の日程として使える。
pub fn complete_to_matchings(n: usize) -> Vec<Vec<(usize, usize)>> {
    assert!(n > 0 && n % 2 == 0);
    let md = n - 1;
    (0..md)
        .map(|a| {
            let mut res = Vec::with_capacity(n / 2);
            res.push((n - 1, a));
            let (mut x, mut y) = (a, a);
            for _ in 0..n / 2 - 1 {
                x = (x + md - 1) % md;
                y = (y + 1) % md;
                res.push((x, y));
            }
            res
        })
        .collect()
}

/// 偶数頂点の完全グラフ K_n を、n / 2 - 1 本のハミルトン閉路と 1 つの完全マッチングに分解する。
/// マッチングは `m[2i]` と `m[2i+1]` が組。
pub fn complete_to_cycles_and_matching(n: usize) -> (Vec<Vec<usize>>, Vec<usize>) {
    assert!(n > 0 && n % 2 == 0);
    let md = (n - 1) as i64;
    let mut cycles = vec![vec![0usize; n]; n / 2 - 1];
    for a in (0..md - 1).step_by(2) {
        let c = &mut cycles[a as usize / 2];
        // 和が 2a か 2a + 2 になる 2 頂点を結ぶ
        c[0] = a as usize;
        for i in 0..n - 2 {
            let nxt = if i % 2 == 0 {
                2 * a + 2 - c[i] as i64
            } else {
                2 * a - c[i] as i64
            };
            c[i + 1] = nxt.rem_euclid(md) as usize;
        }
        c[n - 1] = md as usize;
    }
    let mut mt = vec![0usize; n];
    for a in 0..(md / 2) as usize {
        mt[2 * a] = a;
        mt[2 * a + 1] = md as usize - 2 - a;
    }
    mt[n - 2] = n - 2;
    mt[n - 1] = n - 1;
    (cycles, mt)
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;

    fn rand_graph<const D: bool>(n: usize, m: usize, simple: bool) -> Graph<i64, D> {
        let mut g = Graph::new(n);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..m {
            let (a, b) = (rng(n as u64) as usize, rng(n as u64) as usize);
            if simple && (a == b || !seen.insert((a.min(b), a.max(b)))) {
                continue;
            }
            g.add(a, b, 1);
        }
        g.build();
        g
    }

    fn adj_of<const D: bool>(g: &Graph<i64, D>) -> Vec<Vec<bool>> {
        let mut adj = vec![vec![false; g.n()]; g.n()];
        for e in g.edges() {
            adj[e.frm][e.to] = true;
            if !D {
                adj[e.to][e.frm] = true;
            }
        }
        adj
    }

    /// (vs, es) が閉路であること(頂点は相異なり、辺はつながっている)
    fn assert_cycle<const D: bool>(g: &Graph<i64, D>, vs: &[usize], es: &[usize]) {
        assert_eq!(vs.len(), es.len() + 1);
        assert_eq!(vs[0], *vs.last().unwrap());
        let mut inner = vs[..es.len()].to_vec();
        inner.sort();
        inner.dedup();
        assert_eq!(inner.len(), es.len());
        let mut ee = es.to_vec();
        ee.sort();
        ee.dedup();
        assert_eq!(ee.len(), es.len());
        for (i, &e) in es.iter().enumerate() {
            let ed = &g.edges()[e];
            let fwd = ed.frm == vs[i] && ed.to == vs[i + 1];
            let bwd = ed.to == vs[i] && ed.frm == vs[i + 1];
            assert!(fwd || (!D && bwd));
        }
    }

    #[test]
    fn graph_util() {
        for _ in 0..200 {
            let n = 1 + rng(8) as usize;
            let g = rand_graph::<true>(n, rng(15) as usize, false);
            let h = reverse_graph(&g);
            for (e, f) in g.edges().iter().zip(h.edges()) {
                assert_eq!((e.frm, e.to, e.id), (f.to, f.frm, f.id));
            }
            // 歩道を作って辺の列に直す
            let ug = rand_graph::<false>(n, 1 + rng(15) as usize, false);
            let mut vs = vec![ug.edges()[0].frm];
            let mut used = vec![false; ug.m()];
            loop {
                let v = *vs.last().unwrap();
                let Some(e) = ug[v].iter().find(|e| !used[e.id]) else {
                    break;
                };
                used[e.id] = true;
                vs.push(e.to);
            }
            let es = vs_to_es(&ug, &vs, false);
            let mut sorted = es.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted.len(), es.len());
            for (i, &e) in es.iter().enumerate() {
                let ed = &ug.edges()[e];
                assert!((ed.frm, ed.to) == (vs[i], vs[i + 1]) || (ed.to, ed.frm) == (vs[i], vs[i + 1]));
            }
            let mp = edge_id_map(&ug);
            for e in ug.edges() {
                let hit = mp[&(e.frm.min(e.to), e.frm.max(e.to))];
                let f = &ug.edges()[hit];
                assert_eq!((f.frm.min(f.to), f.frm.max(f.to)), (e.frm.min(e.to), e.frm.max(e.to)));
            }
            // 誘導部分グラフ
            let sub: Vec<usize> = (0..n).filter(|_| rng(2) == 0).collect();
            let r = ug.rearrange(&sub, true);
            let want: Vec<usize> = ug
                .edges()
                .iter()
                .filter(|e| sub.contains(&e.frm) && sub.contains(&e.to))
                .map(|e| e.id)
                .collect();
            let mut got: Vec<usize> = r.edges().iter().map(|e| e.id).collect();
            got.sort();
            assert_eq!(got, want);
            for e in r.edges() {
                let o = &ug.edges()[e.id];
                assert!((sub[e.frm], sub[e.to]) == (o.frm, o.to) || (sub[e.frm], sub[e.to]) == (o.to, o.frm));
            }
            assert_eq!(ug.deg_array().iter().sum::<usize>(), 2 * ug.m());
        }
        let (g, lr) = bracket_graph(b"(()())()");
        assert_eq!(lr, [(0, 8), (0, 6), (1, 3), (3, 5), (6, 8)]);
        let es: Vec<(usize, usize)> = g.edges().iter().map(|e| (e.frm, e.to)).collect();
        assert_eq!(es, [(0, 1), (1, 2), (1, 3), (0, 4)]);
        // 木を有向にする
        let mut t: Graph<i64, false> = Graph::new(4);
        t.add(1, 0, 5);
        t.add(1, 2, 6);
        t.add(3, 2, 7);
        t.build();
        let d = t.to_directed_tree(2);
        let es: Vec<(usize, usize, i64)> = d.edges().iter().map(|e| (e.frm, e.to, e.cost)).collect();
        assert_eq!(es, [(1, 0, 5), (2, 1, 6), (2, 3, 7)]);
    }

    #[test]
    fn find_cycles_match_naive() {
        for _ in 0..1500 {
            let n = 1 + rng(8) as usize;
            let g = rand_graph::<false>(n, rng(14) as usize, true);
            let adj = adj_of(&g);
            // C4
            let mut has_c4 = false;
            for a in 0..n {
                for b in 0..n {
                    for c in 0..n {
                        for d in 0..n {
                            let distinct = a != b && a != c && a != d && b != c && b != d && c != d;
                            has_c4 |= distinct && adj[a][b] && adj[b][c] && adj[c][d] && adj[d][a];
                        }
                    }
                }
            }
            match find_c4(&g) {
                None => assert!(!has_c4),
                Some((a, b, c, d)) => {
                    let mut v = [a, b, c, d];
                    v.sort();
                    assert!(v.windows(2).all(|w| w[0] != w[1]));
                    assert!(adj[a][b] && adj[b][c] && adj[c][d] && adj[d][a]);
                }
            }
            // 単純閉路の長さを全部数える(頂点の部分集合ごとの DP)
            let cycle_lens = |adj: &Vec<Vec<bool>>, directed: bool| -> Vec<bool> {
                let mut has = vec![false; n + 1];
                for s in 0..n {
                    // s を最小の頂点とする閉路。dp[mask][v] = s から mask を通って v に来られる
                    let mut dp = vec![vec![false; n]; 1 << n];
                    dp[1 << s][s] = true;
                    for mask in 0..1usize << n {
                        for v in 0..n {
                            if !dp[mask][v] {
                                continue;
                            }
                            let len = mask.count_ones() as usize;
                            if adj[v][s] && (len >= 3 || (directed && len >= 1)) {
                                has[len] = true;
                            }
                            for w in s + 1..n {
                                if adj[v][w] && mask & (1 << w) == 0 {
                                    dp[mask | 1 << w][w] = true;
                                }
                            }
                        }
                    }
                }
                has
            };
            let lens = cycle_lens(&adj, false);
            match find_odd_cycle(&g) {
                None => assert!((1..=n).all(|l| l % 2 == 0 || !lens[l])),
                Some((vs, es)) => {
                    assert!(es.len() % 2 == 1);
                    assert_cycle(&g, &vs, &es);
                }
            }
            match find_even_cycle(&g) {
                None => assert!((1..=n).all(|l| l % 2 == 1 || !lens[l])),
                Some((vs, es)) => {
                    assert!(es.len() % 2 == 0 && es.len() >= 4);
                    assert_cycle(&g, &vs, &es);
                }
            }
            // 有向の奇閉路
            let dg = rand_graph::<true>(n, rng(14) as usize, false);
            let dadj = adj_of(&dg);
            let dl = cycle_lens(&dadj, true);
            match find_odd_cycle(&dg) {
                None => assert!((1..=n).all(|l| l % 2 == 0 || !dl[l])),
                Some((vs, es)) => {
                    assert!(es.len() % 2 == 1);
                    assert_cycle(&dg, &vs, &es);
                }
            }
            // 推移的でない 3 つ組
            let mut exists = false;
            for a in 0..n {
                for b in 0..n {
                    for c in 0..n {
                        exists |= a != c && adj[a][b] && adj[b][c] && !adj[a][c];
                    }
                }
            }
            match find_nontransitive_triple(&g) {
                None => assert!(!exists),
                Some((a, b, c)) => assert!(a != c && adj[a][b] && adj[b][c] && !adj[a][c]),
            }
        }
    }

    #[test]
    fn find_path_through_specified_matches_naive() {
        for _ in 0..400 {
            let n = 2 + rng(6) as usize;
            let g = rand_graph::<false>(n, rng(12) as usize, true);
            let adj = adj_of(&g);
            let (s, t) = (0, 1);
            let need: Vec<usize> = (2..n).filter(|_| rng(4) == 0).collect();
            // 全部の単純な道を調べる
            let mut best: Option<usize> = None;
            let mut firsts = vec![];
            let mut st = vec![(vec![s], 1usize << s)];
            while let Some((path, mask)) = st.pop() {
                let v = *path.last().unwrap();
                if v == t {
                    if need.iter().all(|&x| mask & (1 << x) != 0) {
                        let len = path.len() - 1;
                        if best.is_none_or(|b| len < b) {
                            best = Some(len);
                            firsts.clear();
                        }
                        if best == Some(len) {
                            firsts.push(path[1]);
                        }
                    }
                    continue;
                }
                for w in 0..n {
                    if adj[v][w] && mask & (1 << w) == 0 {
                        let mut p = path.clone();
                        p.push(w);
                        st.push((p, mask | 1 << w));
                    }
                }
            }
            match find_path_through_specified(&g, s, t, &need) {
                None => assert_eq!(best, None),
                Some((len, v)) => {
                    assert_eq!(Some(len), best);
                    assert!(firsts.contains(&v));
                }
            }
        }
    }

    #[test]
    fn find_vertex_cover_matches_naive() {
        for _ in 0..500 {
            let n = 1 + rng(9) as usize;
            let g = rand_graph::<false>(n, rng(16) as usize, true);
            let covers = |mask: usize| {
                g.edges()
                    .iter()
                    .all(|e| mask & (1 << e.frm) != 0 || mask & (1 << e.to) != 0)
            };
            let opt = (0..1usize << n)
                .filter(|&m| covers(m))
                .map(|m| m.count_ones() as usize)
                .min()
                .unwrap();
            for k in 0..=n {
                match find_vertex_cover(&g, k) {
                    None => assert!(k < opt),
                    Some(s) => {
                        assert!(k >= opt && s.len() <= k);
                        assert!(covers(s.iter().fold(0, |m, &v| m | 1 << v)));
                    }
                }
            }
        }
    }

    #[test]
    fn degree_sequence_matches_naive() {
        // 6 頂点までの全次数列を、全グラフの列挙と比べる
        for n in 0..=6usize {
            let pairs: Vec<(usize, usize)> = (0..n).flat_map(|a| (a + 1..n).map(move |b| (a, b))).collect();
            let mut ok = std::collections::BTreeSet::new();
            let mut ok_tree = std::collections::BTreeSet::new();
            for mask in 0..1usize << pairs.len() {
                let mut deg = vec![0usize; n];
                let mut uf = ac_library::Dsu::new(n.max(1));
                let mut cnt = 0;
                for (i, &(a, b)) in pairs.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        deg[a] += 1;
                        deg[b] += 1;
                        uf.merge(a, b);
                        cnt += 1;
                    }
                }
                if n > 0 && cnt == n - 1 && uf.size(0) == n {
                    ok_tree.insert(deg.clone());
                }
                ok.insert(deg);
            }
            let mut deg = vec![0usize; n];
            loop {
                assert_eq!(check_degree_sequence(&deg), ok.contains(&deg), "{deg:?}");
                for (res, tree) in [
                    (construct_from_degree_sequence(&deg), false),
                    (construct_from_degree_sequence_tree(&deg), true),
                ] {
                    let want = if tree {
                        ok_tree.contains(&deg)
                    } else {
                        ok.contains(&deg)
                    };
                    assert_eq!(res.is_some(), want, "{deg:?} {tree}");
                    if let Some(es) = res {
                        let mut d = vec![0usize; n];
                        let mut seen = std::collections::BTreeSet::new();
                        for &(a, b) in &es {
                            assert!(a != b && seen.insert((a.min(b), a.max(b))));
                            d[a] += 1;
                            d[b] += 1;
                        }
                        assert_eq!(d, deg);
                        if tree {
                            let mut uf = ac_library::Dsu::new(n);
                            es.iter().for_each(|&(a, b)| {
                                uf.merge(a, b);
                            });
                            assert!(es.len() == n - 1 && uf.size(0) == n);
                        }
                    }
                }
                // 次の次数列(n + 1 進法で数え上げ)
                let mut i = 0;
                while i < n && deg[i] == n {
                    deg[i] = 0;
                    i += 1;
                }
                if i == n {
                    break;
                }
                deg[i] += 1;
            }
        }
        // 大きめ: ランダムなグラフの次数列から作り直す
        for _ in 0..200 {
            let n = 1 + rng(40) as usize;
            let g = rand_graph::<false>(n, rng(200) as usize, true);
            let deg = g.deg_array();
            let es = construct_from_degree_sequence(&deg).unwrap();
            let mut d = vec![0; n];
            let mut seen = std::collections::BTreeSet::new();
            for &(a, b) in &es {
                assert!(a != b && seen.insert((a.min(b), a.max(b))));
                d[a] += 1;
                d[b] += 1;
            }
            assert_eq!(d, deg);
        }
    }

    #[test]
    fn decompose_complete_is_valid() {
        let key = |a: usize, b: usize| (a.min(b), a.max(b));
        for n in (2..=12usize).step_by(2) {
            // ハミルトン路
            let paths = complete_to_paths(n, n / 2);
            let mut seen = std::collections::BTreeSet::new();
            for p in &paths {
                let mut q = p.clone();
                q.sort();
                assert_eq!(q, (0..n).collect::<Vec<_>>());
                for w in p.windows(2) {
                    assert!(seen.insert(key(w[0], w[1])));
                }
            }
            assert_eq!(seen.len(), n * (n - 1) / 2);
            // マッチング
            let ms = complete_to_matchings(n);
            let mut seen = std::collections::BTreeSet::new();
            for m in &ms {
                let mut vs: Vec<usize> = m.iter().flat_map(|&(a, b)| [a, b]).collect();
                vs.sort();
                assert_eq!(vs, (0..n).collect::<Vec<_>>());
                for &(a, b) in m {
                    assert!(seen.insert(key(a, b)));
                }
            }
            assert_eq!(seen.len(), n * (n - 1) / 2);
            // 閉路とマッチング
            let (cycles, mt) = complete_to_cycles_and_matching(n);
            let mut seen = std::collections::BTreeSet::new();
            for c in &cycles {
                let mut q = c.clone();
                q.sort();
                assert_eq!(q, (0..n).collect::<Vec<_>>());
                for i in 0..n {
                    assert!(seen.insert(key(c[i], c[(i + 1) % n])));
                }
            }
            for i in 0..n / 2 {
                assert!(seen.insert(key(mt[2 * i], mt[2 * i + 1])));
            }
            assert_eq!(seen.len(), n * (n - 1) / 2);
        }
        for n in (1..=11usize).step_by(2) {
            let cycles = complete_to_cycles(n, (n - 1) / 2);
            let mut seen = std::collections::BTreeSet::new();
            for c in &cycles {
                let mut q = c.clone();
                q.sort();
                assert_eq!(q, (0..n).collect::<Vec<_>>());
                for i in 0..n {
                    assert!(seen.insert(key(c[i], c[(i + 1) % n])));
                }
            }
            assert_eq!(seen.len(), n * (n - 1) / 2);
        }
    }
}
