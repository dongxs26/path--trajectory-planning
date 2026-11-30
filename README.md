# 路径与轨迹规划实验

三维 26 邻域 A*、顺序可见图路径缩短、C² 五次 Hermite 插值与连续碰撞检查。

## 快速运行

需要 Python 3.9 或更新版本。终端进入本项目目录后执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Windows 可将 `python3` 换成 `python`，激活命令改为 `.venv\Scripts\activate`。

默认参数为 100 个圆柱、种子 0、0.5 m 网格，起点 `(1,2,0)`，终点 `(18,18,3)`。程序生成两个窗口后统一显示：

1. 三维障碍、路径点与连续轨迹。
2. x、y、z 随时间变化的三个子图，包含原路径点标记。

运行结果同时保存在 `results/demo/`。无桌面环境或只需保存结果时：

```bash
python main.py --no-show
```

如果终端环境默认采用 Agg 等非交互绘图后端，使用 `--no-show` 查看生成的 PNG；要打开窗口需在有图形界面的 Python 环境中运行。Matplotlib 常用的 Tk、Qt、macOS 后端均可使用，不需要额外的规划算法包。

## 参数和输出

```bash
python main.py --seed 0 --obstacles 150 --resolution 0.5 --output results/custom
python main.py --start 1 2 0 --goal 18 18 3 --no-show
python main.py --help
```

| 文件 | 内容 |
| --- | --- |
| `path_3d.png` | 三维路径结果图 |
| `trajectory_xyz.png` | 三轴轨迹与路径点图 |
| `raw_path.csv` / `path.csv` | 原始 A* 路径 / 最终缩短路径，单位 m |
| `waypoints.csv` | 路径点到达时刻及坐标 |
| `trajectory.csv` | 时间、位置、速度、加速度；含全部节点时刻 |
| `trajectory_coefficients.npz` | 归一化时间幂基系数、Bézier 控制点及节点时刻 |
| `environment.json` | 随机种子、工作空间与实际圆柱数据 |
| `metrics.json` | 长度、耗时、误差、连续安全标志和采样指标 |

非法起终点或无可行网格路径时，程序向终端输出原因，以退出码 2 结束。不会偷偷更换地图、移动端点或删除附近障碍。例如种子 1 和 5 的默认端点与膨胀障碍冲突，属于预期的输入无效情形。


## 复现实验

```bash
python experiments.py
python -m unittest discover -s tests -v
```

`experiments.py` 遍历障碍数 50、100、150，种子 0–9，共 30 个场景；再用种子 0、100 个障碍分别测试网格 0.25、0.5、1.0 m。输出到 `results/benchmark/`，同时提供 JSON 和 UTF-8 CSV。CSV 为软件读取输出，不依赖 Excel。

每张地图计时一次，计时不含场景生成、绘图和写文件；搜索时间包含网格准备，轨迹时间包含安全认证。不同 Python/NumPy 版本、机器负载会改变耗时，固定种子下路径几何和节点误差应基本一致。实验采用 NumPy 旧版 `RandomState` 序列以维持与 `np.random.seed(seed)` 的生成规则一致。

随包保留的实测结果：

- 每种密度有 2 个非法端点场景；24 个有效场景全部规划成功。所有 30 条记录均保留，未重采样。
- 默认路径从 25.166715 m 缩短到 23.821318 m，缩短约 5.35%，最终保留 3 点。
- 默认轨迹的节点误差约为 5.33e-15 m，全部多项式段通过连续安全检查。
- 基准环境：Python 3.9.6、NumPy 2.0.2、Matplotlib 3.9.4、macOS ARM64。
- 干净环境另已验证：Python 3.12.14、NumPy 2.5.5、Matplotlib 3.11.2；14 项测试通过，入口运行成功。记录见 `results/verification/`。

## 方法说明与结果解释

1. A* 在当前有限网格图上最短。缩短阶段在原始路径顶点构成的顺序可见图上最短，不承诺连续空间的全局最短路径。
2. 检测线段与有限高度圆柱的整段相交，不只检测端点。相切视为碰撞，障碍安全余量为 0.2 m，线段检测另使用 1e-9 m 数值保护。
3. 轨迹严格经过最终路径的全部点，不必经过缩短前被删除的原始网格点。按欧氏长度分配段时长，名义速度 1 m/s 不代表最大速度限制。
4. 每段五次多项式共享节点位置、速度与零加速度，保证 C²。安全检测使用 Bézier 凸包的包围盒和 de Casteljau 递归细分，而非仅检查离散采样点。最大深度 22，包围盒边界容差为 1e-11 m；无法排除风险就拒绝候选。
5. 按 `1, 1/2, ..., 1/4096, 0` 尝试统一节点速度比例。比例为零时，在每个节点停顿，几何路径仍安全且时间轨迹仍为 C²。这种回退较保守，在 150 障碍的 8 个有效样本中全部触发，报告已分析其代价。
6. `sampled_min_obstacle_clearance_m` 是采样点到实体圆柱表面的最小水平净空，用于结果分析；`safety_certified` 则来自整段曲线检查。采样长度、峰值速度及峰值加速度也属于采样统计量。
7. 不包含飞行器姿态、推力、电机输入和闭环控制，不将几何安全及 C² 连续等同于完整动力学可执行性。


