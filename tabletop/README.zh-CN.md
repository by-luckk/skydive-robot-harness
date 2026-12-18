# X5 桌面双臂实验

[观看全部 96 轮](https://by-luckk.github.io/skydive-robot-harness/tabletop/) · [每轮测量结果](episodes.csv) · [环境和资产准备](README.md)

Astra 协助开发、调试策略。仿真时由 RUA 的 Python 视觉控制器根据任务指令、三路机载 RGB、相机标定和机械臂读数决定动作。没有让 SkyDive 或 Astra 在每一步看图选动作。原 RoboDojo 的 54 个回放和本页分别计分。

| 任务 | 通过 | 看什么 |
| --- | --- | --- |
| 滑轨抽屉 | 52/64 | 两个偏转方向各 26/32。23 次双手同时夹持，29 次单手完成。 |
| 转轴柜门 | 11/12 | 四款门体各测三种角度。失败一轮在松手后仅打开 27.05°。 |
| NeDO 短袖 | 16/20 | 平铺 5/5，平移偏转 5/5，自然下落 6/10。 |

**先看一对对照。** [C11](https://by-luckk.github.io/skydive-robot-harness/tabletop/#C11) 最后已经很小，但无法证实完整的三次双手搬运。[C12](https://by-luckk.github.io/skydive-robot-harness/tabletop/#C12) 换了下落初态，按顺序完成了三折。点「初态」和「末帧」可快速比较，再播放整段核对过程。

## 跑一次柜门

在仓库根目录执行。柜门场景已包含在仓库内。需要 Python 3.12、MuJoCo 和可用的 OpenGL 渲染环境。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r tabletop/requirements.txt
python -m tabletop.run x5_door 0 door-demo 1
python -m tabletop.score results/tabletop/door-demo
```

参数依次为任务、资产编号、未使用过的运行名、初态种子。运行完成后读取 `verdict.json`。抽屉和衣物的外部资产需另外准备，详见[上游依赖和示例](README.md#optional-asset-preparation)。

## 怎样计分

家具要实际夹住把手，撤爪后抽屉仍打开至少 90% 行程，柜门至少打开 30°。上衣先左折，再右折，最后双手把下摆朝领口折。每折都需要两手带起布料，撤手后紧凑稳定。领口精确对齐只作附加诊断。全程没有翻板、吸附或绑点。NeDO 收到夹爪运动，布料反力未回传 X5。

场景参数、物体位姿、接触、布料节点及评分只在仿真或离线评测侧使用。结果属于开发回归，无法直接估计真机成功率。
