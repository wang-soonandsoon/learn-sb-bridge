# Bridge

## MNIST 可视化
mmmmmmmmmsdsdsdsd
### 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 运行

```bash
python scripts/show_mnist.py
```

输出文件：`outputs/mnist_grid.png`（每次随机采样 6x6 张 MNIST 图片并保存）。

## MNIST 子集加载

```bash
python -c "from mnist_sb.data import load_digit_subset; x,y=load_digit_subset(3,16,split='train'); print(x.shape,y.shape,int(y.min()),int(y.max()))"
```

## PCA 潜变量（scikit-learn）

拟合并保存 PCA（pickle）：

```bash
python scripts/fit_pca.py --digits "3,8" --n 2000 --k 32
```

会输出类似：`outputs/pca_digits-3-8_n2000_k32.pkl`

原图 vs 重建图示例（保存到 `outputs/recon.png`）：

```bash
python scripts/recon_demo.py --model outputs/pca_digits-3-8_n2000_k32.pkl --digits "3,8" --n 36
```

也可以不提供 `--model`（会自动拟合 PCA），例如：

```bash
python scripts/recon_demo.py --digits "3,8" --n 36 --k 32 --fit-n 2000
```

## Sinkhorn + 转换

使用 Sinkhorn 耦合 + barycentric projection 做 digit 转换（默认先用 PCA 降到 k 维再做 OT）：

```bash
python scripts/convert.py --src 3 --tgt 8 --n 256 --k 32 --eps 0.1 --iters 200
```

输出文件：`outputs/convert_3to8.png`（左：src，右：converted）。

## 扩散桥（Brownian Bridge）

从一个 `src` 样本的潜变量 `z0` 到转换后的 `z1`，采样 `T` 帧路径并 decode：

```bash
python scripts/bridge_demo.py --src 3 --tgt 8 --n 256 --k 32 --eps 0.1 --iters 200 --T 12 --sigma 0.5
```

输出文件：`outputs/bridge_3to8.png`（一行从 `t=0` 到 `t=T`）。
