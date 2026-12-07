//! 一般グラフの重み最大マッチング(Edmonds の主双対法、O(N^3))。
//!
//! 既存の実装コードは参照せず、公開されたアルゴリズムの記述だけから書いた自作の実装。
//! 参考にした記述:
//! - J. Edmonds, "Paths, trees, and flowers", Canad. J. Math. 17 (1965)
//! - J. Edmonds, "Maximum matching and a polyhedron with 0,1-vertices", J. Res. NBS 69B (1965)
//! - Z. Galil, "Efficient Algorithms for Finding Maximum Matching in Graphs",
//!   ACM Computing Surveys 18(1) (1986)(O(N^3) にするための最小スラック辺の管理)

use crate::graph::base::Graph;

// region: WeightedMatching requires=Graph
/// マッチングの結果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Matching {
    /// 選んだ辺の重みの和。
    pub weight: i64,
    /// 選んだ辺 (u, v)。u < v で、u の昇順。
    pub pairs: Vec<(usize, usize)>,
    /// mate[v] = 相手の頂点(いなければ None)。長さ n。
    pub mate: Vec<Option<usize>>,
}

/// 重み最大マッチング(辺数は最大とは限らない)。重み <= 0 の辺と自己ループは無視し、
/// 多重辺は最も重いものを使う。|w| <= 10^9、N <= 500 でオーバーフローしない。O(N^3)。
pub fn max_weight_matching(g: &Graph<i64, false>) -> Matching {
    solve_transformed(g, i64::max, |w| w)
}

/// 辺数最大のマッチングのうち重み最大のもの。重みの符号は問わない。自己ループは無視し、
/// 多重辺は最も重いものを使う。|w| <= 10^9、N <= 500 でオーバーフローしない。O(N^3)。
pub fn max_weight_max_cardinality_matching(g: &Graph<i64, false>) -> Matching {
    let k = cardinality_bonus(g);
    solve_transformed(g, i64::max, |w| w + k)
}

/// 重み最小の完全マッチング。重みの符号は問わない。自己ループは無視し、多重辺は最も軽いものを使う。
/// 完全マッチングがなければ(n が奇数のときも) None。|w| <= 10^9、N <= 500 でオーバーフローしない。O(N^3)。
pub fn min_weight_perfect_matching(g: &Graph<i64, false>) -> Option<Matching> {
    let k = cardinality_bonus(g);
    let m = solve_transformed(g, i64::min, |w| k - w);
    (m.pairs.len() * 2 == g.n()).then_some(m)
}

/// 全辺に足すと「辺数が多いマッチングほど必ず重い」ようになる定数 K。
/// M = max|w| とすると、k+1 本のマッチングの重みは (k+1)(K-M) 以上、k 本は k(K+M) 以下。
/// k <= n/2 なので K > (n+1)M なら前者が勝つ。K - w も K + w も正なので、全辺が使ってよい辺になる。
/// K + M <= 502 * 10^9 程度で、内部で 2 倍しても双対変数や重みの和は 10^15 程度に収まる。
fn cardinality_bonus(g: &Graph<i64, false>) -> i64 {
    let m = g.edges().iter().map(|e| e.cost.abs()).max().unwrap_or(0);
    (g.n() as i64 + 1) * m + 1
}

/// 多重辺を `pick` でまとめ、`transform` 後の重みで重み最大マッチングを解く。
/// 返す重みは元の重み(まとめた後のもの)の和。
fn solve_transformed(g: &Graph<i64, false>, pick: fn(i64, i64) -> i64, transform: impl Fn(i64) -> i64) -> Matching {
    let n = g.n();
    let mut orig: Vec<Option<i64>> = vec![None; n * n];
    for e in g.edges() {
        if e.frm == e.to {
            continue;
        }
        for (a, b) in [(e.frm, e.to), (e.to, e.frm)] {
            let c = &mut orig[a * n + b];
            *c = Some(c.map_or(e.cost, |x| pick(x, e.cost)));
        }
    }
    // 重みを 2 倍しておくと、双対の更新量(スラックの半分になることがある)が常に整数になる
    let wt: Vec<i64> = orig.iter().map(|c| c.map_or(0, |w| transform(w).max(0) * 2)).collect();
    let mate = Edmonds::new(n, wt).run();
    let mut pairs = vec![];
    let mut weight = 0;
    for (u, &m) in mate.iter().enumerate() {
        if let Some(v) = m {
            if u < v {
                pairs.push((u, v));
                weight += orig[u * n + v].unwrap();
            }
        }
    }
    Matching { weight, pairs, mate }
}

/// 交互木でのラベル。S は根(露出頂点)から偶数距離、T は奇数距離。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Label {
    Free,
    S,
    T,
}

/// 双対を動かした結果、次に起きること。
enum Event {
    /// S の頂点の y が 0 になった。もう改善できない
    Optimal,
    /// S の頂点 x と未ラベルの頂点 v の辺がタイトになった
    Grow(usize, usize),
    /// S の頂点 x から別の S の花への辺がタイトになった
    Tight(usize),
    /// T の花 b の z が 0 になった
    Expand(usize),
}

/// Edmonds の主双対法による重み最大マッチング(正の重みの辺だけを使う)。
///
/// 二部グラフのハンガリアン法と同じく、双対変数 y を持ち「スラック = y_u + y_v - 2w >= 0」を保ちながら、
/// スラック 0 の辺(タイトな辺)だけで交互木を伸ばす。二部グラフと違い S どうしの辺で奇閉路ができるので、
/// それを 1 つの頂点(花 = blossom)に縮め、花にも双対変数 z >= 0 を持たせる。花の内部の辺のスラックには
/// 両端を含む花の z が加わり、z > 0 の花は中の辺がタイトなまま縮めて扱える。
///
/// 1 回の段で増加路を 1 本探す。タイトな辺で進めなくなったら双対を d だけ動かす。
/// S の頂点は y -= d、T の頂点は y += d、最上位の S の花は z += 2d、T の花は z -= 2d。
/// これで木の中のタイトな辺はタイトなまま、木の外へ向かう辺のスラックだけが減る。d は次の 4 つの最小:
/// 1. S の頂点の y の最小(露出頂点の y が 0 になれば相補性が成り立ち最適)
/// 2. S の頂点と未ラベルの頂点を結ぶ辺のスラック(0 になれば木を伸ばせる)
/// 3. 別々の S の花を結ぶ辺のスラックの半分(両端が d ずつ減るため。0 になれば花か増加路ができる)
/// 4. T の花の z の半分(z が負になる前に花を開いて中身を木に戻す)
///
/// 内部の y は教科書の双対変数の 2 倍(上の式の 2w はそのため)。頂点は 0..n、花は n..2n の番号を使い回す。
struct Edmonds {
    n: usize,
    /// 2 倍済みの重み。0 は辺なし。
    wt: Vec<i64>,
    mate: Vec<Option<usize>>,
    /// 頂点は y、花は z。
    dual: Vec<i64>,
    /// 最上位の花(頂点 1 個も花とみなす)にだけ意味がある。
    label: Vec<Label>,
    /// 木の親から自分へ入る辺 (親側の頂点, 自分側の頂点)。S なら親は T でこの辺はマッチ辺
    /// (自分側は底)、T なら親は S で非マッチ辺。根は None。
    label_edge: Vec<Option<(usize, usize)>>,
    /// 頂点を含む最上位の花。
    top: Vec<usize>,
    parent: Vec<Option<usize>>,
    /// 花を作る奇閉路。children[0] が底を含む子で、edges[i] は children[i] と children[i+1] を結ぶ辺
    /// (children[i] 側の頂点, children[i+1] 側の頂点)。奇数番目の辺がマッチ辺。
    children: Vec<Vec<usize>>,
    edges: Vec<Vec<(usize, usize)>>,
    /// 花の中で外とマッチしうる唯一の頂点。
    base: Vec<usize>,
    unused: Vec<usize>,
    in_use: Vec<bool>,
    /// 頂点 v への、S の頂点からのスラック最小の辺の S 側の端。
    /// S の頂点の y はそろって減るので、大小関係は双対の更新で崩れない。
    best_from_s: Vec<Option<usize>>,
    /// S の最上位の花から別の S の花へ出るスラック最小の辺。
    best_ss: Vec<Option<(usize, usize)>>,
    /// この段で作った S の花が持つ、相手の S の花ごとの最小スラック辺の候補。
    /// これがあると花を作るときに全辺を見直さずに済み、段あたり O(N^2) に収まる。
    ss_list: Vec<Option<Vec<(usize, usize)>>>,
    queue: Vec<usize>,
    mark: Vec<usize>,
    stamp: usize,
}

impl Edmonds {
    fn new(n: usize, wt: Vec<i64>) -> Self {
        let maxw = wt.iter().copied().max().unwrap_or(0);
        let mut dual = vec![0; 2 * n];
        // 全頂点 y = max w なら全辺のスラックが非負で始まる
        dual[..n].fill(maxw);
        Edmonds {
            n,
            wt,
            mate: vec![None; n],
            dual,
            label: vec![Label::Free; 2 * n],
            label_edge: vec![None; 2 * n],
            top: (0..n).collect(),
            parent: vec![None; 2 * n],
            children: vec![vec![]; 2 * n],
            edges: vec![vec![]; 2 * n],
            base: (0..2 * n).collect(),
            unused: (n..2 * n).rev().collect(),
            in_use: vec![false; 2 * n],
            best_from_s: vec![None; n],
            best_ss: vec![None; 2 * n],
            ss_list: vec![None; 2 * n],
            queue: vec![],
            mark: vec![0; 2 * n],
            stamp: 0,
        }
    }

    fn slack(&self, u: usize, v: usize) -> i64 {
        self.dual[u] + self.dual[v] - 2 * self.wt[u * self.n + v]
    }

    fn is_top(&self, b: usize) -> bool {
        if b < self.n {
            self.top[b] == b
        } else {
            self.in_use[b] && self.parent[b].is_none()
        }
    }

    fn leaves(&self, b: usize, out: &mut Vec<usize>) {
        if b < self.n {
            out.push(b);
        } else {
            for &c in &self.children[b] {
                self.leaves(c, out);
            }
        }
    }

    fn leaves_of(&self, b: usize) -> Vec<usize> {
        let mut out = vec![];
        self.leaves(b, &mut out);
        out
    }

    fn run(mut self) -> Vec<Option<usize>> {
        while self.stage() {}
        self.mate
    }

    /// 1 段を実行する。増加したら true、もう改善できなければ false。
    fn stage(&mut self) -> bool {
        self.label.fill(Label::Free);
        self.label_edge.fill(None);
        self.best_from_s.fill(None);
        self.best_ss.fill(None);
        self.ss_list.fill(None);
        self.queue.clear();
        for v in 0..self.n {
            // 露出頂点を含む花はその頂点が底なので、根になれる
            if self.mate[v].is_none() && self.label[self.top[v]] == Label::Free {
                self.assign_label(v, Label::S, None);
            }
        }
        while !self.grow() {
            if !self.adjust_dual() {
                return false;
            }
        }
        // 増加で木は壊れる。z = 0 の S の花は縮めておく理由がないので開く
        for b in self.n..2 * self.n {
            if self.is_top(b) && self.label[b] == Label::S && self.dual[b] == 0 {
                self.expand(b, true);
            }
        }
        true
    }

    fn assign_label(&mut self, w: usize, t: Label, from: Option<usize>) {
        let b = self.top[w];
        self.label[b] = t;
        self.label_edge[b] = from.map(|p| (p, w));
        match t {
            Label::S => {
                let vs = self.leaves_of(b);
                self.queue.extend(vs);
            }
            Label::T => {
                // T の花の底は必ずマッチしている(露出なら根として S になっているはず)。相手側が S になる
                let bs = self.base[b];
                let m = self.mate[bs].unwrap();
                self.assign_label(m, Label::S, Some(bs));
            }
            Label::Free => unreachable!(),
        }
    }

    /// キューの S の頂点からタイトな辺をたどる。増加したら true。
    fn grow(&mut self) -> bool {
        while let Some(v) = self.queue.pop() {
            for u in 0..self.n {
                if self.wt[v * self.n + u] == 0 {
                    continue;
                }
                let (bv, bu) = (self.top[v], self.top[u]);
                if bv == bu {
                    continue;
                }
                let s = self.slack(v, u);
                match self.label[bu] {
                    Label::Free if s == 0 => self.assign_label(u, Label::T, Some(v)),
                    Label::Free | Label::T => {
                        if self.best_from_s[u].is_none_or(|x| self.slack(x, u) > s) {
                            self.best_from_s[u] = Some(v);
                        }
                    }
                    Label::S if s == 0 => {
                        if self.tight_ss(v, u) {
                            return true;
                        }
                    }
                    Label::S => {
                        if self.best_ss[bv].is_none_or(|(x, y)| self.slack(x, y) > s) {
                            self.best_ss[bv] = Some((v, u));
                        }
                        if let Some(list) = &mut self.ss_list[bv] {
                            list.push((v, u));
                        }
                    }
                }
            }
        }
        false
    }

    /// 別々の S の花を結ぶタイトな辺 (v, u)。同じ木なら花を作り、別の木なら増加する。増加したら true。
    fn tight_ss(&mut self, v: usize, u: usize) -> bool {
        match self.common_base(v, u) {
            Some(base) => {
                self.add_blossom(base, v, u);
                false
            }
            None => {
                self.augment(v, u);
                true
            }
        }
    }

    /// S の花から、木で 2 つ上の S の花。根なら None。
    fn s_grandparent(&self, b: usize) -> Option<usize> {
        let (t, _) = self.label_edge[b]?;
        let (p, _) = self.label_edge[self.top[t]].unwrap();
        Some(self.top[p])
    }

    /// v, u から交互に根へ登り、先に合流した S の花の底を返す。合流しなければ別の木。
    fn common_base(&mut self, v: usize, u: usize) -> Option<usize> {
        self.stamp += 1;
        let mut a = Some(self.top[v]);
        let mut b = Some(self.top[u]);
        while a.is_some() || b.is_some() {
            if let Some(x) = a {
                if self.mark[x] == self.stamp {
                    return Some(self.base[x]);
                }
                self.mark[x] = self.stamp;
                a = self.s_grandparent(x);
            }
            std::mem::swap(&mut a, &mut b);
        }
        None
    }

    /// 木の親をたどって `stop` の手前まで集める。辺は (親側, 子側)。
    fn path_to(&self, start: usize, stop: usize) -> (Vec<usize>, Vec<(usize, usize)>) {
        let (mut bs, mut es) = (vec![], vec![]);
        let mut b = start;
        while b != stop {
            let (x, y) = self.label_edge[b].unwrap();
            bs.push(b);
            es.push((x, y));
            b = self.top[x];
        }
        (bs, es)
    }

    /// 底 `base` の花から v 側と u 側へ伸びる 2 本の木の道と辺 (v, u) でできる奇閉路を縮める。
    fn add_blossom(&mut self, base: usize, v: usize, u: usize) {
        let bb = self.top[base];
        let (pv, ev) = self.path_to(self.top[v], bb);
        let (pu, eu) = self.path_to(self.top[u], bb);
        // 閉路の向き: bb から v 側を下って v、辺 (v, u)、u 側を登って bb へ戻る
        let mut ch = vec![bb];
        ch.extend(pv.iter().rev());
        ch.extend(pu.iter());
        let mut es: Vec<(usize, usize)> = ev.iter().rev().copied().collect();
        es.push((v, u));
        es.extend(eu.iter().map(|&(x, y)| (y, x)));

        let nb = self.unused.pop().unwrap();
        self.in_use[nb] = true;
        self.base[nb] = base;
        self.dual[nb] = 0;
        self.label[nb] = Label::S;
        self.label_edge[nb] = self.label_edge[bb];
        for &c in &ch {
            self.parent[c] = Some(nb);
            for x in self.leaves_of(c) {
                self.top[x] = nb;
            }
        }
        // T だった子は S になるので、その頂点からも木を伸ばす
        for &c in &ch {
            if self.label[c] == Label::T {
                let vs = self.leaves_of(c);
                self.queue.extend(vs);
            }
        }
        self.build_ss_list(nb, &ch);
        self.children[nb] = ch;
        self.edges[nb] = es;
    }

    /// 新しい花 nb について、相手の S の花ごとの最小スラック辺をまとめる。
    /// 候補を持たない子(1 頂点、前の段からある花、元 T)は全辺を見る。各頂点がこうなるのは段に 1 回だけ。
    fn build_ss_list(&mut self, nb: usize, ch: &[usize]) {
        let n = self.n;
        let mut cand = vec![];
        for &c in ch {
            match self.ss_list[c].take() {
                Some(list) if self.label[c] == Label::S => cand.extend(list),
                _ => {
                    for x in self.leaves_of(c) {
                        cand.extend((0..n).filter(|&y| self.wt[x * n + y] > 0).map(|y| (x, y)));
                    }
                }
            }
            self.best_ss[c] = None;
        }
        let mut bucket: Vec<Option<(usize, usize)>> = vec![None; 2 * n];
        for (x, y) in cand {
            let by = self.top[y];
            if by == nb || self.label[by] != Label::S {
                continue;
            }
            let s = self.slack(x, y);
            if bucket[by].is_none_or(|(a, b)| self.slack(a, b) > s) {
                bucket[by] = Some((x, y));
            }
        }
        let list: Vec<(usize, usize)> = bucket.into_iter().flatten().collect();
        self.best_ss[nb] = list.iter().copied().min_by_key(|&(x, y)| self.slack(x, y));
        self.ss_list[nb] = Some(list);
    }

    fn next_event(&self) -> Option<(i64, Event)> {
        let n = self.n;
        let mut best: Option<(i64, Event)> = None;
        let mut offer = |d: i64, e: Event| {
            if best.as_ref().is_none_or(|(bd, _)| d < *bd) {
                best = Some((d, e));
            }
        };
        for v in 0..n {
            match self.label[self.top[v]] {
                Label::S => offer(self.dual[v], Event::Optimal),
                Label::Free => {
                    if let Some(x) = self.best_from_s[v] {
                        offer(self.slack(x, v), Event::Grow(x, v));
                    }
                }
                Label::T => {}
            }
        }
        for b in 0..2 * n {
            if !self.is_top(b) {
                continue;
            }
            match self.label[b] {
                Label::S => {
                    if let Some((x, y)) = self.best_ss[b] {
                        let s = self.slack(x, y);
                        debug_assert!(s % 2 == 0);
                        offer(s / 2, Event::Tight(x));
                    }
                }
                Label::T if b >= n => offer(self.dual[b] / 2, Event::Expand(b)),
                _ => {}
            }
        }
        best
    }

    /// 双対を動かし、その結果起きることを処理する。改善の余地がなければ false。
    fn adjust_dual(&mut self) -> bool {
        let Some((d, event)) = self.next_event() else {
            return false;
        };
        let n = self.n;
        for v in 0..n {
            match self.label[self.top[v]] {
                Label::S => self.dual[v] -= d,
                Label::T => self.dual[v] += d,
                Label::Free => {}
            }
        }
        for b in n..2 * n {
            if self.is_top(b) {
                match self.label[b] {
                    Label::S => self.dual[b] += 2 * d,
                    Label::T => self.dual[b] -= 2 * d,
                    Label::Free => {}
                }
            }
        }
        match event {
            Event::Optimal => return false,
            Event::Grow(x, v) => self.assign_label(v, Label::T, Some(x)),
            // x を走査し直せば、タイトになった辺が grow で見つかる
            Event::Tight(x) => self.queue.push(x),
            Event::Expand(b) => self.expand(b, false),
        }
        true
    }

    /// 花 b を開き、子を最上位にする。
    /// 段の途中(T の花)では、入口の子から底の子までの偶数長の道を木に戻し、残りの子は未ラベルにする。
    fn expand(&mut self, b: usize, endstage: bool) {
        let ch = std::mem::take(&mut self.children[b]);
        let es = std::mem::take(&mut self.edges[b]);
        for &c in &ch {
            self.parent[c] = None;
            for x in self.leaves_of(c) {
                self.top[x] = c;
            }
        }
        if endstage {
            for &c in &ch {
                if c >= self.n && self.dual[c] == 0 {
                    self.expand(c, true);
                }
            }
        } else {
            let (p, w) = self.label_edge[b].unwrap();
            let k = ch.len();
            let i = ch.iter().position(|&c| c == self.top[w]).unwrap();
            for &c in &ch {
                self.label[c] = Label::Free;
                self.label_edge[c] = None;
            }
            self.label[ch[i]] = Label::T;
            self.label_edge[ch[i]] = Some((p, w));
            // 奇数番目からは前向き、偶数番目からは後ろ向きに進むと、底の子まで偶数本の辺で着く
            let forward = i % 2 == 1;
            let step = |j: usize| {
                if forward {
                    (es[j].0, es[j].1, (j + 1) % k)
                } else {
                    (es[j - 1].1, es[j - 1].0, j - 1)
                }
            };
            let mut j = i;
            while j != 0 {
                // マッチ辺で S の子へ、非マッチ辺で次の T の子へ進む
                let (a, c, nj) = step(j);
                self.label[ch[nj]] = Label::S;
                self.label_edge[ch[nj]] = Some((a, c));
                let vs = self.leaves_of(ch[nj]);
                self.queue.extend(vs);
                let (a, c, nj2) = step(nj);
                self.label[ch[nj2]] = Label::T;
                self.label_edge[ch[nj2]] = Some((a, c));
                j = nj2;
            }
        }
        self.in_use[b] = false;
        self.label[b] = Label::Free;
        self.label_edge[b] = None;
        self.best_ss[b] = None;
        self.ss_list[b] = None;
        self.unused.push(b);
    }

    /// 花 b の中のマッチングを付け替え、b の頂点 v を新しい底にする。
    /// 閉路上を v の子から底の子まで偶数本の辺でたどり、マッチ辺と非マッチ辺を入れ替える。
    fn rotate_base(&mut self, b: usize, v: usize) {
        if b < self.n {
            return;
        }
        let mut c = v;
        while self.parent[c] != Some(b) {
            c = self.parent[c].unwrap();
        }
        self.rotate_base(c, v);
        let k = self.children[b].len();
        let i = self.children[b].iter().position(|&x| x == c).unwrap();
        // 新しくマッチ辺になる辺の番号
        let to_match: Vec<usize> = if i % 2 == 1 {
            (i + 1..k).step_by(2).collect()
        } else {
            (0..i.saturating_sub(1)).rev().step_by(2).collect()
        };
        for e in to_match {
            let (x, y) = self.edges[b][e];
            let (cx, cy) = (self.children[b][e], self.children[b][(e + 1) % k]);
            self.rotate_base(cx, x);
            self.rotate_base(cy, y);
            self.mate[x] = Some(y);
            self.mate[y] = Some(x);
        }
        self.children[b].rotate_left(i);
        self.edges[b].rotate_left(i);
        self.base[b] = v;
    }

    /// タイトな辺 (v, u) で 2 本の木の根どうしをつなぐ増加路に沿ってマッチングを反転する。
    fn augment(&mut self, v: usize, u: usize) {
        for (mut s, mut j) in [(v, u), (u, v)] {
            loop {
                let bs = self.top[s];
                self.rotate_base(bs, s);
                self.mate[s] = Some(j);
                let Some((x, _)) = self.label_edge[bs] else {
                    break;
                };
                let bt = self.top[x];
                let (p, w) = self.label_edge[bt].unwrap();
                self.rotate_base(bt, w);
                self.mate[w] = Some(p);
                s = p;
                j = w;
            }
        }
    }
}
// endregion

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::rng;
    use std::time::Instant;

    fn make(n: usize, es: &[(usize, usize, i64)]) -> Graph<i64, false> {
        let mut g = Graph::new(n);
        for &(u, v, w) in es {
            g.add(u, v, w);
        }
        g.build();
        g
    }

    /// 自己ループを除き、多重辺を pick でまとめた表。
    fn table(n: usize, es: &[(usize, usize, i64)], pick: fn(i64, i64) -> i64) -> Vec<Option<i64>> {
        let mut t = vec![None; n * n];
        for &(u, v, w) in es {
            if u != v {
                for (a, b) in [(u, v), (v, u)] {
                    let c: &mut Option<i64> = &mut t[a * n + b];
                    *c = Some(c.map_or(w, |x| pick(x, w)));
                }
            }
        }
        t
    }

    /// mask の頂点だけを使うマッチングの (辺数, 重み) の辞書順最大。perfect なら全頂点を使うものに限る。
    fn brute(
        n: usize,
        t: &[Option<i64>],
        mask: usize,
        perfect: bool,
        memo: &mut [Option<Option<(i64, i64)>>],
    ) -> Option<(i64, i64)> {
        if mask == 0 {
            return Some((0, 0));
        }
        if let Some(r) = memo[mask] {
            return r;
        }
        let i = mask.trailing_zeros() as usize;
        let rest = mask & !(1 << i);
        let mut best = if perfect {
            None
        } else {
            brute(n, t, rest, perfect, memo)
        };
        for j in 0..n {
            if rest & (1 << j) != 0 {
                if let Some(w) = t[i * n + j] {
                    if let Some((c, s)) = brute(n, t, rest & !(1 << j), perfect, memo) {
                        let cand = (c + 1, s + w);
                        if best.is_none_or(|b| cand > b) {
                            best = Some(cand);
                        }
                    }
                }
            }
        }
        memo[mask] = Some(best);
        best
    }

    /// 重みだけで比べる最大(辺数は問わない)。
    fn brute_weight(n: usize, t: &[Option<i64>]) -> i64 {
        let mut dp = vec![0i64; 1 << n];
        for mask in 1..1usize << n {
            let i = mask.trailing_zeros() as usize;
            let rest = mask & !(1 << i);
            let mut b = dp[rest];
            for j in 0..n {
                if rest & (1 << j) != 0 {
                    if let Some(w) = t[i * n + j] {
                        b = b.max(dp[rest & !(1 << j)] + w);
                    }
                }
            }
            dp[mask] = b;
        }
        dp[(1 << n) - 1]
    }

    fn check_valid(n: usize, t: &[Option<i64>], m: &Matching) {
        assert_eq!(m.mate.len(), n);
        let mut sum = 0;
        let mut used = vec![false; n];
        for w in m.pairs.windows(2) {
            assert!(w[0].0 < w[1].0);
        }
        for &(u, v) in &m.pairs {
            assert!(u < v);
            assert!(!used[u] && !used[v]);
            used[u] = true;
            used[v] = true;
            assert_eq!(m.mate[u], Some(v));
            assert_eq!(m.mate[v], Some(u));
            sum += t[u * n + v].expect("存在しない辺");
        }
        for v in 0..n {
            assert_eq!(m.mate[v].is_some(), used[v]);
        }
        assert_eq!(sum, m.weight);
    }

    fn check(n: usize, es: &[(usize, usize, i64)]) {
        let g = make(n, es);
        let full = (1usize << n) - 1;

        let tmax = table(n, es, i64::max);
        let tpos: Vec<Option<i64>> = tmax.iter().map(|c| c.filter(|&w| w > 0)).collect();
        let m = max_weight_matching(&g);
        check_valid(n, &tpos, &m);
        assert_eq!(m.weight, brute_weight(n, &tpos), "max_weight {n} {es:?}");

        let m = max_weight_max_cardinality_matching(&g);
        check_valid(n, &tmax, &m);
        let mut memo = vec![None; 1 << n];
        let b = brute(n, &tmax, full, false, &mut memo).unwrap();
        assert_eq!((m.pairs.len() as i64, m.weight), b, "max_card {n} {es:?}");

        // 重みを反転すれば、重み最小の完全マッチングは辞書順最大で比べられる
        let tmin = table(n, es, i64::min);
        let tneg: Vec<Option<i64>> = tmin.iter().map(|c| c.map(|w| -w)).collect();
        let mut memo = vec![None; 1 << n];
        let b = brute(n, &tneg, full, true, &mut memo);
        match (min_weight_perfect_matching(&g), b) {
            (None, None) => {}
            (Some(m), Some((_, s))) => {
                check_valid(n, &tmin, &m);
                assert_eq!(m.weight, -s, "min_perfect {n} {es:?}");
            }
            (m, b) => panic!("min_perfect {n} {es:?} {m:?} {b:?}"),
        }
    }

    #[test]
    fn hand_cases() {
        let g = make(0, &[]);
        assert_eq!(
            max_weight_matching(&g),
            Matching {
                weight: 0,
                pairs: vec![],
                mate: vec![]
            }
        );
        assert_eq!(min_weight_perfect_matching(&g).unwrap().weight, 0);
        let g = make(1, &[(0, 0, 5)]);
        assert_eq!(max_weight_matching(&g).mate, vec![None]);
        assert!(min_weight_perfect_matching(&g).is_none());

        // 道 0-1-2-3
        let g = make(4, &[(0, 1, 3), (1, 2, 5), (2, 3, 3)]);
        assert_eq!(max_weight_matching(&g).pairs, vec![(0, 1), (2, 3)]);
        let g = make(4, &[(0, 1, 2), (1, 2, 5), (2, 3, 2)]);
        let m = max_weight_matching(&g);
        assert_eq!((m.weight, m.pairs), (5, vec![(1, 2)]));
        let m = max_weight_max_cardinality_matching(&g);
        assert_eq!((m.weight, m.pairs), (4, vec![(0, 1), (2, 3)]));
        assert_eq!(min_weight_perfect_matching(&g).unwrap().weight, 4);

        // 三角形 + ひげ: 花を縮めてから外へ増加する
        let g = make(4, &[(0, 1, 6), (1, 2, 6), (2, 0, 6), (2, 3, 1)]);
        assert_eq!(max_weight_matching(&g).weight, 7);
        assert_eq!(min_weight_perfect_matching(&g).unwrap().pairs, vec![(0, 1), (2, 3)]);

        // 負の辺だけ(多重辺)
        let g = make(2, &[(0, 1, -4), (0, 1, -7)]);
        assert_eq!(max_weight_matching(&g).weight, 0);
        assert_eq!(max_weight_max_cardinality_matching(&g).weight, -4);
        assert_eq!(min_weight_perfect_matching(&g).unwrap().weight, -7);
    }

    #[test]
    fn random_vs_brute() {
        for it in 0..8000 {
            let n = 1 + rng(10) as usize;
            let wmax = [3u64, 20, 1_000_000_000][it % 3];
            let mut es = vec![];
            if it % 4 == 0 {
                // ほぼ完全グラフ(入れ子の花ができやすい)
                for u in 0..n {
                    for v in u + 1..n {
                        if rng(10) != 0 {
                            es.push((u, v, rng(2 * wmax + 1) as i64 - wmax as i64));
                        }
                    }
                }
            }
            for _ in 0..rng(31) {
                let (u, v) = (rng(n as u64) as usize, rng(n as u64) as usize);
                es.push((u, v, rng(2 * wmax + 1) as i64 - wmax as i64));
            }
            check(n, &es);
        }
    }

    #[test]
    fn timing() {
        let n = if cfg!(debug_assertions) { 150 } else { 500 };
        let mut es = vec![];
        for u in 0..n {
            for v in u + 1..n {
                es.push((u, v, 1 + rng(1_000_000) as i64));
            }
        }
        let g = make(n, &es);
        let t = Instant::now();
        let a = max_weight_matching(&g);
        let t1 = t.elapsed();
        let b = max_weight_max_cardinality_matching(&g);
        let t2 = t.elapsed();
        let c = min_weight_perfect_matching(&g).unwrap();
        let t3 = t.elapsed();
        eprintln!(
            "n={n}: max_weight {t1:?}, max_card {:?}, min_perfect {:?}",
            t2 - t1,
            t3 - t2
        );
        assert_eq!(a.pairs.len() * 2, n);
        assert_eq!(b.weight, a.weight);
        assert_eq!(c.pairs.len() * 2, n);
        assert!(t3.as_secs() < 10);
    }

    /// 実装とは別に書いた照合(重み最大のみ、重みは 0 以下も混ぜる)
    #[test]
    fn independent_check() {
        fn dp(n: usize, w: &[Vec<i64>]) -> i64 {
            let mut f = vec![0i64; 1 << n];
            for mask in 1usize..1 << n {
                let i = mask.trailing_zeros() as usize;
                let rest = mask & !(1 << i);
                let mut best = f[rest];
                for j in 0..n {
                    if rest & (1 << j) != 0 && w[i][j] > 0 {
                        best = best.max(f[rest & !(1 << j)] + w[i][j]);
                    }
                }
                f[mask] = best;
            }
            f[(1 << n) - 1]
        }
        for _ in 0..20000 {
            let n = 1 + rng(10) as usize;
            let m = rng(30) as usize;
            let wmax = [2, 5, 100][rng(3) as usize];
            let es: Vec<(usize, usize, i64)> = (0..m)
                .map(|_| (rng(n as u64) as usize, rng(n as u64) as usize, rng(wmax) as i64 - 1))
                .collect();
            let mut w = vec![vec![0i64; n]; n];
            for &(a, b, c) in &es {
                if a != b {
                    w[a][b] = w[a][b].max(c);
                    w[b][a] = w[a][b];
                }
            }
            let mut g: Graph<i64, false> = Graph::new(n);
            for &(a, b, c) in &es {
                g.add(a, b, c);
            }
            g.build();
            let res = max_weight_matching(&g);
            assert_eq!(res.weight, dp(n, &w), "{} {:?}", n, es);
            let sum: i64 = res.pairs.iter().map(|&(u, v)| w[u][v]).sum();
            assert_eq!(sum, res.weight);
        }
    }
}
