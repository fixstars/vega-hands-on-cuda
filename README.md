<!-- Copyright (c) 2026 Fixstars Corporation. All rights reserved. -->
<!-- SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary -->

# Fixstars Vega(TM) ハンズオン課題プログラム image-registration

画像の位置合わせプログラム。2本の `.mp4` 動画を読み込み、フレーム毎に
特徴点ベースの位置合わせを行い、重ね合わせた結果を `.mp4` 動画として出力します。

## apm パッケージの導入

```bash
cd vega-hands-on-cuda
apm install
```

OpenCode使用時は `.agents/` 以下のディレクトリにスキル群が配置されます。

## リモート開発環境

ハンズオンではコード編集は手元のPCで行い、ビルド・実行は SSH 経由でリモートのGPUサーバで行います。

### リモートサーバについて

主催者から配布される下記情報をもとにサーバへの接続設定してください。

- ユーザ名 `<user>`
- ホスト `<host>`
- パスワード (初回の鍵登録時のみ使用)

以下の手順では `<user>` と `<host>` を実際の値に置き換えて実行してください。

### 鍵の生成と登録

ハンズオン用の公開鍵認証の鍵ペアを作成し、リモートサーバへ公開鍵を登録します。。

```bash
ssh-keygen -t ed25519 -f ~/.ssh/vega_handson_key -N ""
ssh-copy-id -i ~/.ssh/vega_handson_key.pub <user>@<host>
```

### ローカルからリモートへコードを同期

リモート環境へソースコードやテストデータを同期します。
同期するためのスクリプトとして `./scripts/sync.sh` を使用してください。

※ スクリプト内部で `rsync` コマンドを使います。インストールされていない場合は、別途インストールしてください。

```bash
./scripts/sync.sh <user>@<host>
```

スクリプトが完了するとリモートサーバ上のホームディレクトリに
ソースコード等がコピーされます。

### リモートでビルド

本リポジトリのビルドに必要な開発環境はリモートサーバ上に用意されています。
ファイルの同期ができたら、ssh経由でビルドコマンドを実行します。

```bash
ssh -i ~/.ssh/vega_handson_key <user>@<host>
cd ~/vega-hands-on-cuda 
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

ビルドが成功するとリモートの `~/vega-hands-on-cuda/build/image_registration` が生成されます。


### リモートで実行

本課題で生成されるプログラムは `image_registration <input1> <input2> <output> <each frame result>` の書式で実行できます。
実行もリモート上で実施してください。

リモートサーバ上でプログラムを実行する。

```bash
cd ~/vega-hands-on-cuda
./build/image_registration data/input1.mp4 data/input2.mp4 output/output.mp4 output/result.json
```

### 成果物をローカルへ回収

`scp` で結果を回収できます。特に開発中は result.json を確認しましょう。

手元で実行:

```bash
# result.json を取得
scp -i ~/.ssh/vega_handson_key <user>@<host>:~/vega-hands-on-cuda/output/result.json ./output/

# 動画を取得
scp -i ~/.ssh/vega_handson_key <user>@<host>:~/vega-hands-on-cuda/output/output.mp4 ./output/
```

### 結果の比較

`scripts/compare.py` で2つの `result.json` を比較できます。各フレームの H 行列で代表点を再投影し、その距離差 [ピクセル] の統計 (最大値・平均値・ワーストフレーム) を出力します。

```bash
python3 scripts/compare.py <result_a.json> <result_b.json>
```

## テストデータ

`data/` 以下に評価用データとして `input1.mp4` / `input2.mp4` が用意されています。
