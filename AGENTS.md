<!-- Copyright (c) 2026 Fixstars Corporation. All rights reserved. -->
<!-- SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary -->

# image-registration

画像の位置合わせを行うプログラム。
ユーザの指示に従ってプログラムの改善活動を行う。

## 開発について

会話は全て日本語で行う。

ビルド方法や実行方法に関してはREADME.mdを参照する。

テストデータは `./data` にあるものを使うこと。

変換行列の評価は `./scripts/compare.py` で行うことができる。
再投影後の座標は数ピクセル程度の誤差に抑えること。

画像の入出力や描画処理はデバッグ用途なので高速化は行わない。

## コーディング規約

基本的には自由ですが以下の点は守ること。

- ソースコード中のコメントは英語で書くこと
- 前後のコードと同じようなテイストになるように実装すること
- GPU化に際してOpenCVへの依存は減らすように実装すること
  - 入出力バッファの利用に留めOpenCVのGPUモジュールは使わないこと
  - まだ変換されていない処理はOpenCV依存で良い、無理に直さない
