# RUA 真机相机标定与启动复核

[English guide](README.md) · [采集接口](rua_capture.py) · [手眼求解](rua_handeye.py) · [启动复核](rua_recheck.py)

**首次标定用一张 A4 板，至少摆放三次。启动复核只需平放一次，每台相机同步拍一张。** 适用于固定头部相机和一台或多台刚性安装的腕机。过程只用 RGB、内参、实测法兰位姿、桌面高度和标定板。无需已知相机外参、物体资料或神经网络权重。可以用粗外参引导取景，拟合器本身不依赖初值。完成后撤掉板。

当前完成了标定板、设备无关采集接口、自动求解、验收和几何技能接入。未连接真机，也没有自动发出运动指令。实机需对接厂商驱动，先确认运动范围，选择能看清板的静止姿态。标定只验证相机几何，不能保证机械臂、夹具、接触或避障精度。

## 选板与打印

| 打印文件 | `board_id` | 棋盘格 | 格边 / 标记边 | 内角点 | 适用情况 |
|---|---|---:|---:|---:|---|
| [标准 A4](boards/board-a4.pdf) | `standard`，默认 | 7 × 9 | 25 / 18 mm | 48 | 头机和腕机都能清晰检测时优先使用，局部遮挡时可见点更多 |
| [大格 A4](boards/board-wide-a4.pdf) | `wide` | 4 × 5 | 45 / 33 mm | 12 | 头机离得远、视场大或分辨率低时优先试，尽量让全板入镜 |

按 A4 纵向、实际尺寸 **100%** 打印，关掉适应页面。用尺核实横竖两条标尺的端点间距均为 100 mm。将纸贴在平整硬板上，测量平放时印刷面高出桌面的距离 `board_surface_above_table_mm`，计入背板、胶和纸厚。棋盘外框左上角为板坐标原点，X 向右，Y 向下，Z 指向纸内，单位为 mm。

两板使用同一字典的不同标记 ID。建采集会话时指定 `board_id`，求解器将其写入外参文件，复核时自动沿用。旧文件未记录板型时按 `standard` 处理。请用同一板型完成一轮采集和复核，切换板型时重新建会话。不要把两种板的角点混在一起。

## 现场操作

1. 先在最远的平放位置和预计的倾斜位置试拍。每台相机每帧至少需 8 个非共线内角点，横纵方向各跨 50 mm。可用 `session.inspect(camera, split, sample)` 预检。若标准板角点不足，试大格板或提高相机原生分辨率并更新对应内参。
2. 头部保持固定，腕机相对法兰固定。两臂正运动学须在同一基座坐标系，Z 轴垂直桌面向上。各相机固定分辨率、焦距与裁切方式。内参使用对应原图的针孔矩阵和畸变参数。已经去畸变时填矫正后的内参及零畸变。鱼眼原图需先用厂家模型矫正。
3. 按表采集。每个姿态停止晃动后再拍，传感器与编码器使用同一时钟。记录图像曝光时的实测关节正解，使用法兰坐标。校准时不要把指令目标或已经偏移的夹爪中心当作法兰。

| 摆放 | 分组 | 固定头部 | 每台腕机 | 用途 |
|---|---|---:|---:|---|
| A 平放 | fit | 1 帧 | 建议 12 个姿态，至少 8 个 | 左右、远近和不同俯仰，绕至少两个不平行的轴转动 |
| A 保持不动 | hold | 无 | 建议 4 个新姿态，至少 3 个 | 留出测量，不进入拟合 |
| B 倾斜并固定 | tilt | 1 帧 | 至少 3 个新姿态 | 建议约 25° 至 35°，角度和支点无需测量 |
| C 重新平放 | check | 1 帧 | 至少 3 个新姿态 | 离 A 中心至少 50 mm，在实际操作区偏侧。仅验证 |
| 其他平放位置 | check_2、check_3 等 | 各 1 帧 | 每位置至少 3 个 | 建议覆盖远端及两侧，扩展验证范围 |

一次放置期间，所有相机都拍完再挪板。A 的两组要连续采。**双腕的最低采样量是每腕 17 个姿态、头部 3 张，共 37 个观测。** 推荐的基本配置每腕 22 个姿态。每次放置期间，同一腕机的不同姿态之间至少平移 10 mm 或转动 4°，仅平移不能确定手眼关系。B 相对 A 的实际倾角应大于 12° 且小于 80°。每次独立平放验证均须将板中心相对 A 移开至少 50 mm。

## 求解与验收

记 T(A←B) 为将 B 系坐标变换到 A 系的齐次矩阵。腕部测量满足

    T(基座←板) = T(基座←法兰) · T(法兰←腕机) · T(腕机←板)

头部测量满足

    T(基座←板) = T(基座←头机) · T(头机←板)

先对同一平放位置做逐图 PnP 和 Park 手眼初解。然后固定内参，以原图角点重投影误差做带稳健损失的联合最小二乘，拟合两次摆放的板位姿和全部相机外参。验证组不修改外参。C 位置用腕机恢复新板位姿，再用头图核对。参考 [OpenCV 手眼标定接口和可观测条件](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html) 及 [ChArUco 检测约定](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html)。

本版统一采用以下工程验收条件。它们适用于本工具的试运行，实际机器人精度仍需实测。

- 每帧重投影残差第 95 百分位不超过 2 px。平放时，反投影到已知板面高度的点与参考板角点之差第 95 百分位不超过 4 mm。首次平面拟合的高度最大偏差不超过 3 mm。
- 只用留出腕图及换位置的验证图生成各相机去畸变像素的凸包。凸包只是覆盖提示，内部没有逐像素精度保证。超出时重新采集更多验证位置。板上共面误差不能代表空间误差。
- 同一基座坐标原点的共同平移无法从图像中发现。上机前请用独立已知点复核基座、桌高、法兰到指尖的偏移与轴向。两臂若各自只有独立的局部基座，须先统一基座。头部可动时，维持固定姿态，或另外标定并接入头部关节正解。
- 发现时间不同步、拍摄运动、参数改变、相机拆装或支架松动时，停止使用旧文件。换班或启动时可把板放回若干工作位置检查。当前程序支持完整重采和重新求解，未实现无板在线漂移补偿。

## 安装与采集接口

从仓库根目录开始，建议使用 Python 3.12 和独立环境。文件夹名和设备 ID 是示例。实际相机配置由设备适配器读入，不提供虚构的内参。

```sh
cd calibration
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

直接打印现成 PDF 无需安装排版工具。若需重建 PDF，执行 `python -m pip install -r requirements-print.txt` 和 `python rua_board.py`。打印尺寸测试还需要 Poppler 的 `pdftoppm`，缺少依赖时该项测试会跳过。

### 先用合成图像跑通采集和求解

在 `calibration/` 内使用上面激活的环境。以下命令生成 49 个合成观测，全程无需设备。重复运行时换一个新目录。

```sh
python demo.py results/demo
python rua_capture.py init results/demo/session results/demo/config.json
python rua_capture.py add results/demo/session results/demo/images/*.json
python rua_capture.py status results/demo/session
python rua_capture.py finish results/demo/session
python rua_handeye.py results/demo/session/capture.json results/demo/profile.json
```

预期输出为 `{"passed": true, "synthetic": true, "failures": []}`。打开生成的 `config.json`、`images/000.json` 和 `images/001.json` 查看设备配置、固定头机和腕机的数据格式。合成外参不能加载到真机。接入实机时另建采集目录，使用实测数据。建议把实拍图像、设备配置和外参保存在 Git 已忽略的 `local/` 目录中。

### 接入真机

`rua_capture.Capture` 是只读采集接口。下例中的 `camera_config` 为以 head 及各腕机名称为键的字典。每项含 `K`、`resolution=[宽,高]` 与 `dist`，按 OpenCV 针孔模型定义。使用时和标定时必须保持镜头、机械安装和采样设置一致。

```python
from rua_capture import Capture
from rua_burst import combine

session = Capture.create("local/rig-session", rig_id=hardware_install_id,
    base_id=common_base_id, clock_id=clock_id, table_z_base_mm=table_height,
    board_surface_above_table_mm=board_height, cameras=camera_config,
    board_id="wide", synthetic=False, max_sync_ms=10.0)  # 与打印板一致

# 每个静止姿态调用一次，同一台设备同一姿态，16 张应在 1 秒内拍完
sample = combine([read_sample(camera) for _ in range(16)])
session.add(camera, split, sample)
print(session.status()["next"])

# 所有分组齐备后才封存
capture_path = session.finish()
```

`read_sample` 需要由设备适配器实现。返回 `rua_capture.Sample`，字段为原生 RGB uint8、曝光时间戳 `image_time_ns`、静止声明 `stationary`、`base_id` 和 `clock_id`。腕部另给 `T_base_flange_mm`、`fk_time_ns`、`fk_source="measured"`。固定头机省略后三项。时间戳用同一时钟的整数纳秒，4 × 4 变换矩阵的平移一律为毫米。单帧模式可用 `session.take(read_sample, camera, split)`。

**连拍可选。** `combine` 接受同一相机、同一静止姿态下 1 秒内的 2 至 32 帧，平均 RGB、法兰平移和旋转，图像与法兰时间各取中位值。每次合并只算一个姿态。适配器负责锁定相机、焦距和曝光并保留原始帧。明显运动、亮度变化、法兰漂移或同步异常会导致整组被拒。不要跨姿态平均或靠重复拍摄凑足独立样本。

也可用 `rua_capture.py init`、`add`、`status`、`finish` 从图像与 JSON 侧车文件采集。配置对应 create 的关键字参数，逐帧文件包括 camera、split 和上述字段，原图改用 image 相对路径。可运行 `tests/test_rua_capture.py` 查看模拟采集器。标定程序只写新文件。

```sh
.venv/bin/python rua_handeye.py local/rig-session/capture.json local/rig-extrinsics.json
```

求解后先检查 `passed` 和 `failures`。输出文件已存在时命令会拒绝覆盖，复标时请使用新文件名。`Rig.load` 只加载通过验收、设备和基座匹配的非合成配置。

## 启动或换班时快速复核

将同款板平放在各机共同验证过的范围内，只需知道印刷面离桌面的高度，无需测量 XY 与平面内转角。每组提供固定头机及**全部**腕机各一张新拍的静止 `Sample`，键名与标定配置一致。默认要求各机曝光跨度、各腕曝光与实测法兰时间差均不超过 10 ms。建议先试一次，再换腕姿复核。多组数据按时间顺序组成列表，组间保持板固定，头机也要重新曝光。换板位置时另起一次复核。

```python
from rua_rig import Rig
from rua_recheck import recheck

rig = Rig.load("local/rig-extrinsics.json", hardware_install_id, base_id=common_base_id)
batch = {"head": head_sample, "left": left_sample, "right": right_sample}
report = recheck(rig, batch, board_surface_above_table_mm=board_height)
print(report["status"], report["advice"], report["failures"])
```

程序先去畸变，只在验证凸包内比较角点。每个视角和每对相机共享的角点集均需至少 8 点、横纵各跨至少 50 mm、凸包面积至少 2,500 mm²。每个视角的板内点距误差、每对相机同名点的板面位置差，分别要求第 95 百分位不超过 4 mm。多组时还会比较各组头机与第一组头机的结果。`views`、`pairs` 保留逐项统计。

| `status` | 处理 |
|---|---|
| `consistent` | 唯一令 `passed=True` 的结果。只表明本次覆盖区域的板面几何相互一致 |
| `insufficient_coverage` | 检查板型、画质、共同可见角点及覆盖范围，缺少覆盖记录时补做独立验证并复标 |
| `invalid_capture` | 检查是否缺相机、混用基座或时钟、重复帧、时间错位、缺少实测法兰位姿 |
| `conflict` | 暂停依赖此标定的测量。核对板厚、板面平整度、同步和支架，重拍仍有冲突时复标 |

复核只读，不修改外参，不驱动设备。**即使各机一致，也无法排除它们相对于物理基座沿桌面的共同平移或绕桌面法向的共同旋转。** 还要用独立已知点核对绝对位置。单一板面也无法验证离开该平面时的精度。

[三机合成复核测试](tests/test_rua_recheck.py)中，标准板与大格板的每对相机同名点位置差的第 95 百分位均小于 0.5 mm。给一只腕的法兰位置增加 12 mm 偏差时检测到冲突。给头机外参和两个法兰读数沿 X 同时增加 90 mm 时，复核依然通过。这是必须单独验证基座的原因。

## 在几何接口中使用标定

复核通过后移除标定板，重新采集同步图像。请从 `snapshot` 返回的去畸变图像 `.rgb` 上选点，可先用 `rig.covers(name, uv)` 查询。平面反投影和双目测量均会拒绝未验证范围内的点。两个像素必须指同一实体点，双目估计的 `sigma_mm` 只描述像素噪声。所有 `xyz_mm` 的 Z 相对桌面。

```python
from rua_rig import Rig
from rua_live_geometry import snapshot
rig = Rig.load("local/rig-extrinsics.json", hardware_install_id, base_id=common_base_id)
head = snapshot(rig, "head", head_sample)
hand = snapshot(rig, wrist_name, wrist_sample)
p = head.locate(head_uv, hand, wrist_uv)
xy_on_table = head.plane(head_uv, 0)
```

## 合成量程实验

以下数据均来自合成相机。测试用固定头机，基准分辨率 640 × 480，焦距 288.13 px，相机光心高出板面 543 mm。保持视场相同，成比例增加渲染分辨率和焦距。四处平放板中心到头机光心的直线距离约为 590、625、680、745 mm。下表是四次独立探测得到的角点数，每帧至少需 8 点才有可能通过。

| 头机原生分辨率 | 标准板，最多 48 点 | 大格板，最多 12 点 |
|---|---|---|
| 640 × 480 | 3、0、0、0 | 12、10、11、7 |
| 1280 × 960 | 46、48、42、31 | 12、12、12、12 |
| 1920 × 1440 | 48、48、48、48 | 12、12、12、12 |

另作四次完整标定，双腕始终为 640 × 480。头机的三帧分别来自平放、倾斜和重新平放，与上表四处探测的板位置不同。

| 头机分辨率 | 板型 | 头机三帧角点 | 验收 | 头机平移 / 旋转误差 |
|---|---|---|---|---|
| 640 × 480 | 标准 | 0、0、4 | 拒绝，首帧角点不足 | 无解 |
| 640 × 480 | 大格 | 10、12、12 | 通过 | 2.63 mm / 0.259° |
| 1280 × 960 | 标准 | 48、48、48 | 通过 | 0.39 mm / 0.041° |
| 1280 × 960 | 大格 | 12、12、12 | 通过 | 0.22 mm / 0.024° |

640 × 480 的大格板在最远处也只找到 7 点。板型、分辨率、倾角和清晰度都会影响结果，以上距离不能当作真机保证值。大格检测在低分辨率漏点时会尝试插值后重检，并将角点映射回原图。插值无法恢复传感器未采集的细节。现场应在最难看清的摆位试拍，再决定板型和采集分辨率。

## 合成噪声实验

另一组标准板的 49 帧渲染图像共检测出 2352 个角点。以生成时的相机姿态作为事后真值，头部平移误差 2.33 mm，旋转误差 0.18°。以下 72 次试验直接给角点坐标和法兰位姿加噪，每组 24 个随机种子，三组使用相同验收条件。

| 独立高斯扰动的标准差 | 配置通过数 | 说明 |
|---|---:|---|
| 角点 0.25 px，位姿 0.15 mm / 0.025° | 24 / 24 | 头、左腕、右腕平移误差中位数分别为 1.42、0.52、0.46 mm |
| 角点 0.5 px，位姿 0.5 mm / 0.1° | 0 / 24 | 逐帧质检未通过 |
| 角点 1 px，位姿 1 mm / 0.25° | 0 / 24 | 逐帧质检未通过 |

另用一组 49 个静止观测做配对测试，每姿态 16 张图像，灰度噪声标准差 3/255，法兰平移及旋转读数独立抖动 0.5 mm 和 0.1°。只取首帧时未通过，头机位置误差 13.99 mm。连拍平均后通过，头机 1.76 mm，左腕 0.93 mm，右腕 0.35 mm。这里扰动的是图像灰度和法兰读数，与表中直接改变角点坐标及对法兰位姿左乘扰动的试验分开统计。**这一次配对通过，不能推断中噪声 24 组已通过。**

平均有助于抑制近似独立、零均值的随机噪声，无法消除持续的时钟偏移、系统性法兰误差、镜头模型误差、板面变形或共同基座偏差。相邻帧噪声可能相关，采集接口也无法自行验证硬件声明是否真实。尚未测量真机误差、耗时或迁移成功率。

## 复现实验

[两板量程记录](validation/range.json) · [72 组压力测试与渲染记录](validation/synthetic.json) · [静止连拍对照](validation/burst.json)

在 `calibration/` 中运行。脚本使用 `tests` 中的合成数据生成器，将三份新结果写入 `results/`。原始对照数据保存在 `validation/`。无需相机、机器人、仿真器或场景数据。

```sh
.venv/bin/python rua_board_range.py
.venv/bin/python rua_validate_rig.py
.venv/bin/python rua_validate_burst.py
```
