

# R4 轮腿底盘传统控制基线（Classical Control）

本仓库存放轮腿机器人 **R4** 的传统控制基线实现与演示视频，涵盖 **MuJoCo** 与 **Isaac Sim (PhysX)** 两个仿真平台的 **1 ms（1000 Hz）闭环控制器**，支持平地行驶、云台跟随、90 rpm 小陀螺及规划退出、双层腿长跳跃与 20 cm 接触式登阶。

## 演示视频

### 1. MuJoCo 1 ms 传统控制集成基线
- 演示视频：[r4-integrated-function-demo.mp4](https://github.com/HAN011/wheelleg-classical-control/blob/integration/r4-classical-mujoco/r4-integrated-function-demo.mp4)（所在分支：`integration/r4-classical-mujoco`）
- 展示内容：云台跟随、平地行驶、90 rpm 小陀螺蹲起与旋转中平动、规划航向退出、跳跃及 20 cm 登阶。

### 2. Isaac Sim (PhysX) 1 ms 传统控制基线
- 演示视频：[r4-isaacsim-dynamic051-full-demo.mp4](https://github.com/HAN011/wheelleg-classical-control/blob/baseline/r4-classical-isaacsim-dynamic051-tuck-pd/r4-isaacsim-dynamic051-full-demo.mp4)（所在分支：`baseline/r4-classical-isaacsim-dynamic051-tuck-pd`）
- 展示内容：站立与云台跟随、直线前进/倒车、原地转向、腿长升降、前后向跳跃与落地、原地/平动/蹲起小陀螺与退出、复位启动与 20 cm 登阶站稳。


---

## 仓库分支说明

| 分支 | 仿真平台 | 核心内容 |
| --- | --- | --- |
| `integration/r4-classical-mujoco` | MuJoCo | `tools/r4_mujoco/` 完整控制器、模型资产、交互入口与评测脚本，根目录附 `r4-integrated-function-demo.mp4` |
| `baseline/r4-classical-isaacsim-dynamic051-tuck-pd` | Isaac Sim (PhysX) | `tools/r4_isaacsim_dynamic051_tuck_pd/` 控制器叠层（1 ms PhysX 接线与空中收腿 PD 切换），根目录附 `r4-isaacsim-dynamic051-full-demo.mp4` |

---

## 控制架构与核心特性

### 1. 1 ms LQR + 闭链 VMC
- **控制节拍**：物理积分、PC 反馈与 LQR 状态反馈均以 **1 ms（1000 Hz）** 同步更新；Isaac Sim 下采用 TGS 24/6 求解器。
- **全身协调控制**：基于 R4 URDF 重算的随腿长变增益 LQR，配合五连杆闭链 VMC 逆解算、气弹簧非线性力补偿及四腿轴力矩输出。
- **轮侧与速度规划**：使用轮编码器位移反馈与 0.30 m/s² 速度斜坡，保留执行器响应、通信延迟及力矩限幅保护。

### 2. 云台跟随与小陀螺规划退出
- **跟随模式**：底盘前向自动对齐云台测量的世界航向。
- **90 rpm 小陀螺**：支持原地旋转、旋转中平动以及旋转中腿长蹲起。
- **规划退出**：退出小陀螺时，根据当前底盘航向与角速度实时规划最优制动轨迹，对齐云台锁定航向后无冲击恢复平动。

### 3. 跳跃与 20 cm 接触式登阶
- **跳跃控制**：180 ms 预蹲斜坡至 19.6 cm，蹬地伸展目标 34.2–35.3 cm；蹬地与空中收腿采用双层腿长 PD（Isaac Sim 空中收腿到达 19.39 cm 目标后切回普通腿长 PD 并锁存），着地后交回 LQR 稳定恢复。
- **20 cm 登阶**：由测距与轮载接触门控驱动，依次执行 **28° 后摆接触** → **84 ms + 64 ms 两段 PD 收腿越过台阶前缘** → **台面承重后 LQR 接手起身站稳**。

---

## 快速开始（MuJoCo 基线）

切换至 `integration/r4-classical-mujoco` 分支后，在 `tools/r4_mujoco/` 目录下准备环境并校验资产：

```bash
cd tools/r4_mujoco
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
sha256sum --quiet -c ASSETS.sha256
bash launch_play.sh
```

### 交互控制按键
- `P`：启动控制（双轮站稳后可执行其他动作）
- `W` / `S`：前进 / 后退
- `A` / `D`：跟随模式下控制云台偏航；小陀螺模式下控制平动方向
- `E` / `Q`：调整目标腿长（站高）
- `J`：触发跳跃
- `F`：开启 / 规划退出 90 rpm 小陀螺
- `C`：在当前车头方向放置 20 cm 台阶并启动登阶（启动时加 `--legacy-step` 可测试 2 cm 台阶）
- `Space`：取消登阶
- `R`：复位仿真

### 固定工况评测脚本（`tools/r4_mujoco/`）
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B evaluate_climb20.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B evaluate_jump_baseline.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B evaluate_spin90.py
```

---

## Isaac Sim (PhysX) 基线说明

`baseline/r4-classical-isaacsim-dynamic051-tuck-pd` 分支提供与冻结运行环境对应的控制器叠层源码（`tools/r4_isaacsim_dynamic051_tuck_pd/`）：
- `frozen_control.py`：1 ms LQR、状态机、小陀螺规划退出与 20 cm 登阶控制逻辑
- `leg_length_pd.py`：空中收腿双层 PD 与到达 19.39 cm 目标后的增益切换锁存
- `physx_control.py`：Isaac Sim PhysX 1 ms 积分与反馈闭环接线（底盘动摩擦 0.51、静摩擦 1.0，TGS 24/6）
- `BASELINE_SOURCE.json`：基线 ID（`csl-r4-isaacsim-classical-1ms-dynamic051-tuck-pd-20261207`）与冻结清单 SHA-256 绑定信息
