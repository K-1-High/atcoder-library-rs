# atcoder-library-rs

競技プログラミング（AtCoder）で使う Rust のライブラリです。提出コードに必要な部分を貼り付けて使います。

A Rust library for competitive programming (AtCoder). Copy the parts you need into your submission.

## 生成AIの利用について

このリポジトリのコードの多くは、生成AIを使って作成・移植しました。AtCoder 生成AI対策ルール（[20261014版](https://info.atcoder.jp/entry/llm-rules-ja)）に従い、コンテスト開始前にここで公開しています。提出コードには、このリポジトリの URL をコメントで記載します。

## 構成

- `src/`: ライブラリ本体。`// region: 名前` から `// endregion` までが貼り付けの単位です。`requires=` に書かれた region にも依存します
- `snippets/zed-rust.json`: エディタ Zed 用のスニペット（`memo!` などのマクロ）
- `examples/`: ベンチマーク

依存クレートは AtCoder のジャッジにあるもの（`ac-library-rs` 0.2.0、`num`、`rustc-hash`）だけです。

## ライセンスと移植元

このリポジトリは [CC0 1.0](LICENSE) で公開します。

次のライブラリから移植・参考にした部分があります。

| 移植元 | ライセンス |
| --- | --- |
| [maspy's library](https://maspypy.github.io/library/) | 作者のサイトで「コピペ使用等，ご自由に利用してください」とされている |
| [AtCoder Library](https://github.com/atcoder/ac-library) | CC0 1.0 |
| [kactl](https://github.com/kth-competitive-programming/kactl) | 移植したファイルは各ファイルに CC0 と明記 |
| [Nachia's library](https://github.com/NachiaVivias/cp-library) | CC0 1.0 |
