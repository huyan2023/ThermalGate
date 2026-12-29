# OpenTherm S1 统一三维数据 Schema

版本：`s1-3d-v1`

## 1. 原始数据

每个 case 包含：

```text
input.mat   [N, 4, L, H, W]
output.mat  [N, L, H, W]
```

原始输入通道：

1. `power_density`
2. `x`
3. `y`
4. `z / layer_index`

原始标签为绝对温度，单位 K。

## 2. 统一存储格式

每个 case 保存为独立目录：

```text
s1_unified/
├── dataset_meta.json
├── HS_SC_refine1/
│   ├── power.npy          [N, 4, 64, 64] float32
│   ├── temperature.npy    [N, 4, 64, 64] float32
│   ├── layer_mask.npy     [N, 4] float16
│   ├── z.npy              [N, 4] float16
│   ├── case_id.npy        [N] int16
│   ├── split.npy          [N] string
│   └── meta.json
└── ...
```

统一空间尺寸为 `64×64`，最大层数为 4；不足 4 层的样本补零并设置 `layer_mask=0`。

## 3. 模型输入通道

模型运行时构造：

| 通道 | 含义 | 形状 |
|---|---|---|
| 0 | 归一化功率密度 | `[D,H,W]` |
| 1 | 归一化 X 坐标 | `[D,H,W]` |
| 2 | 归一化 Y 坐标 | `[D,H,W]` |
| 3 | 层 Z 坐标 | `[D,H,W]` |
| 4 | 层掩码 | `[D,H,W]` |
| 5–12 | case one-hot（8 个 case） | `[D,H,W]` |

坐标统一归一化到 `[-1,1]`。Z 坐标使用每个有效样本的层中心：

```text
z_l = (l + 0.5) / L_valid
```

补零层 `z=0`、`mask=0`。

## 4. 标签

- `temperature.npy`：绝对温度场，K；
- 训练时按训练集统计量标准化；
- 可派生 `delta_T = T - min(T)` 作为辅助目标；
- 评测时反标准化到 K。

## 5. 数据划分

遵循固定索引划分，不随机打乱：

| 样本数 | Train | Val | Test |
|---:|---:|---:|---:|
| 5,000 | 3,600 | 400 | 1,000 |
| 1,000 | 800 | 100 | 100 |

同时建立 leave-one-case-out 跨 case 评测：用 7 个 case 训练，在未见 case 上测试。

## 6. 元数据

`dataset_meta.json` 保存：

- schema 版本；
- 目标尺寸和层数；
- 每个 case 的原始形状、样本数、划分；
- 每个 case 和全局的训练集功率/温度统计量；
- 重采样方法：双线性插值；
- 数据来源和许可证说明。

## 7. 限制

S1 原始输入没有显式材料、TSV、TIM 和边界条件通道，且每个 case 的几何/冷却固定。因此该 schema 适合：

- 三维热扩散算子预训练；
- 固定封装功率→温度场预测；
- 稳态基线评测。

不能直接支持“任意封装结构→温度场”的零样本筛选。后续需扩展几何、材料、界面和边界通道。
