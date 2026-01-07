# Bridge

## MNIST 可视化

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

