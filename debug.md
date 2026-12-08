# SuperMimic PyCharm 调试指南

本机：`E:\EmbodiedAI\supermimic` ｜ GPU = RTX 2080 Ti（22 GB，sm_75）｜ Python 3.13.18

本文只讲**在 PyCharm 里怎么下断点、怎么调试**。依赖与踩坑见 `CLAUDE.md`。

---

## 0. 速查表

| 项 | 值 |
| --- | --- |
| PyCharm 解释器 | 下拉选 `Python 3.13 (supermimic)`（**已注册，不用再配**） |
| 实际路径 | `E:\EmbodiedAI\supermimic\.venv\Scripts\python.exe` |
| 项目模块名 | `supermimic`（配置里已正确引用） |
| 调试配置 | `.run\` 下 6 个共享配置，右上角下拉框直接选 |
| 门禁 | `229 passed` |
| 调试要不要登录 W&B | **不要**。`train (DEBUG, …)` 内置 `WANDB_MODE=offline`，数据只落本地 |

> **一条铁律**：调试一律用配置名里带 **`DEBUG`** 的那两个。原因见 §3。

> **另一条**：调试训练**不需要** `wandb login`。离线模式下 `wandb.init()` 不联网、
> 不需要 key，指标与 checkpoint 都写进 `logs\`（见 §5.4）。只有 `play` /
> `benchmark` 那种要按 run 拉模型的才必须登录（§7）。

---

## 1. 开工前 30 秒自检

在 PyCharm 底部的 **Terminal** 里执行（它继承项目环境）：

```bat
set PYTHONPATH=E:\EmbodiedAI\supermimic\src;E:\EmbodiedAI\mjlab_research\src
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**期望输出**：

```
2.15.0+cu132 True
```

- 报 `No module named 'numpy._core._multiarray_umath'`：`PYTHONPATH` 那行没执行（你的用户变量指向 Anaconda）
- 输出 `False`：先 `nvidia-smi` 确认驱动

> 用 `.run` 里的配置调试时**不需要**手动 set，配置已内置。这步只是确认基础环境。

---

## 2. 六个配置怎么选

打开 PyCharm，右上角下拉框：

| 选择 | 用来干什么 | dynamo | W&B | 实测 |
| --- | --- | --- | --- | --- |
| **`pytest (DEBUG, dynamo off)`** | **调测试，最快验证断点能用** | off | 不涉及 | 2 秒内停住 |
| `pytest (all)` | 跑全量门禁 | on | 不涉及 | 2.6 秒 |
| **`train (DEBUG, 8 envs, dynamo off)`** | **调训练主流程** | off | **offline，免登录** | 15 秒跑完 2 轮 |
| `train (GenCoord-G1, 512 envs)` | 真训练（断点会失效） | on | 需要登录（上传） | 首次 70 秒+/轮 |
| `play (GenCoord-G1, viser)` | 回放（需 W&B 真实 run） | on | 需要登录 | 取决于模型 |
| `benchmark (GenCoord-G1)` | 基准（需 W&B 真实 run） | on | 需要登录 | 取决于模型 |

**下拉框里看不到？** `File → Reload All from Disk`，或重启 PyCharm。

---

## 3. 为什么调试必须关掉 dynamo（实测数据）

我用 Python 断点的底层机制（`sys.settrace`）统计同一函数被命中的行数：

| 执行方式 | 命中行数 |
| --- | --- |
| eager（`TORCHDYNAMO_DISABLE=1`） | **3** |
| `torch.compile` 包装后 | **1**（只有编译期追踪那一次） |

项目里 `_assemble_goal`（`representations.py`）就是被 `torch.compile` 的。第一次调用后图被缓存，**断点再也不命中**，你会以为"断点坏了"。

所以：

- **调试**：用配置名带 `DEBUG` 的（内部设了 `TORCHDYNAMO_DISABLE=1`）
- **测性能**：用不带 `DEBUG` 的

---

## 4. 第一次调试：拿测试练手（2 秒见效果）

1. 右上角下拉选 **`pytest (DEBUG, dynamo off)`**
2. 左侧项目树打开 `tests/test_gencoord.py`
3. 在 `test_output_shapes` 函数体**第一行**点行号，出现红点
4. 点**虫子图标**（Debug，快捷键 `Shift+F9`）

**期望**：几秒内停下来，`Variables` 面板能看到 `rep`、`rep_state` 等张量。

停下来之后常用操作：

| 操作 | 快捷键 |
| --- | --- |
| 单步进入函数 | `F7` |
| 单步跳过 | `F8` |
| 跳出当前函数 | `Shift+F8` |
| 继续到下一个断点 | `F9` |
| 查看表达式 | `Alt+F8`（Evaluate Expression） |
| 看调用栈 | 左侧 `Debug → Frames` |
| 管理断点列表 | `Ctrl+Shift+F8` |

### 4.1 只调一个测试

`Run → Edit Configurations → 选中该配置 → Additional Arguments` 填：

```
-q -x -k test_output_shapes
```

---

## 5. 调试训练主流程

1. 下拉选 **`train (DEBUG, 8 envs, dynamo off)`**
2. 打开 `src/supermimic/runners/supermimic_runner.py`
3. 按下表设断点（行号基于当前 HEAD `5fb9229`，已逐行核对）
4. 点虫子

### 5.1 已验证的断点位置

`runners/supermimic_runner.py`：

| 行 | 代码 | 停下来看什么 |
| --- | --- | --- |
| **600** | `def run(` | 训练总入口，最先停 |
| **627** | `for step in range(self.cfg.max_iterations)` | 主循环，配合 F8 逐轮走 |
| **628** | `num_collected_steps += self.step()` | 每轮采集 |
| **529** | `def step(` | 采集实现 |
| **345** | `def _step_and_store(` | 仿真步进 + 写入缓冲区 |
| **547** | `actions = self.policy_learner.actor(actor_td)` | 策略前向，查观测张量形状 |
| **630** | `for _ in range(should_train(step))` | 判断本轮要不要学 |
| **635** | `self.replay_buffer.sample(...)` | 世界模型训练数据 |
| **646** | `wm_logs = self.world_model_learner.update(data)` | **世界模型训练** |
| **650** | `policy_logs = self.policy_learner.update(starts)` | **策略训练** |

其它文件：

| 文件 | 行 | 代码 | 看什么 |
| --- | --- | --- | --- |
| `learners/wm_learner.py` | 101 | `def update(` | 世界模型损失计算 |
| `learners/policy_learner.py` | 83 | `def update(` | 策略训练（BPTT/AC 共用） |
| `envs/world_model_env.py` | 67 / 84 / 125 | `reset` / `step` / `get_observations` | 世界模型 rollout |
| `models.py` | 46 / 86 / 104 | `Dynamics` / `forward` / `MultiEncoderAE` | 网络结构 |
| `replay_buffer.py` | 43 / 96 | `insert` / `sample` | 缓冲区读写 |

> 行号会随改动漂移。**别死记**：`Ctrl+Shift+F` 搜函数名跳转，再点行号。

### 5.2 最容易踩的坑：learner 断点等不到

`should_train` 的触发率 = `num_envs / 10 / 2048 / 8 × 16`：

| `--num-envs` | 每隔多少步学一次 |
| --- | --- |
| **8**（调试配置） | **1280** ← 永远等不到 |
| 64 | 160 |
| 512 | 20 |
| 2048 | 5 |

调试配置总共只有 16 步（8 env × 2 轮），而且在 603 行之前还有一道门槛（604 行，缓冲区里转移数不足以组成一个 horizon 时会 `continue`）。所以 `learners/*.py` 的断点**不会命中**，日志会显示：

```
WM Learning time: 0.000s
Policy Learning time: 0.000s
```

**这不是 bug，是参数太小。** 要调 learner 就走 §6.1。

### 5.3 首次单步为什么会卡十几秒

MuJoCo Warp 第一次运行要编译 GPU kernel（实测其中一个就 11 秒，全量首次约 70 秒）。**有缓存后每轮只要 0.11 到 0.18 秒**。

- 第一次 F8 等十几秒是正常的，别以为卡死
- 编译期间反复中断会丢缓存，下次又要重编

### 5.4 离线模式：不用登录 wandb

这个配置的重点是**完全本地**：离线跑一遍不需要 `wandb login`、不需要网络，也不需要
`WANDB_API_KEY`。实测（把 `WANDB_BASE_URL` 指向一个死端口来证明没联网）：

```
wandb: W&B syncing is set to `offline` in this directory.
wandb: Run data is saved locally in E:\EmbodiedAI\supermimic\logs\wandb\offline-run-20261208_025244-v8r40gsi
[INFO] Starting training loop for 2 iterations...
[INFO] Offline run: artifact queued locally, prune skipped
```

配置里为此加了 3 个环境变量（都在 `Run → Edit Configurations → Environment variables`）：

| 变量 | 值 | 作用 |
| --- | --- | --- |
| `WANDB_MODE` | `offline` | 不联网、不校验 key；离线目录就是「不上传的本地 run」 |
| `WANDB_DIR` | `E:\EmbodiedAI\supermimic\logs` | 离线 run 落在 `logs\wandb\`，和训练输出同处，不会被 `**/wandb/*` 之外的路径搞散 |
| `PYTHONUNBUFFERED` | `1` | 断点停下前后日志立即刷出，`Debug` 面板不会显示滞后 |

配套的代码改动：离线 run 会**跳过两处只对服务器有意义的调用**，避免出现
`[WARN] Checkpoint artifact log/prune failed: UsageError: No API key configured`
（以前这行会让人误以为配置错了）：

- `train_utils.download_registry_motions` 不涉及（本配置显式传 `--motion-file`）
- `supermimic_runner._init_wandb` 的 registry 链接：离线直接跳过
- `wandb_artifacts.log_model_artifact`：artifact 仍会**排队落盘**，只是跳过服务器端的旧版本清理

**checkpoint 在哪**：`logs\SuperMimic-GenCoord-G1\<时间戳>\` 下的
`world_model.pt` / `actor.pt`（`critic.pt` 视算法而定）。这些和 run 无关，离线也在。

> 注意 `save_interval` 判定是 `step % interval == 0`，而 `step` 从 0 开始，所以
> **每跑一次调试都会在 step 0 存一次盘**（实测该目录约 75 MB）。调几十次后会占几个 GB，
> 定期清一下旧的：
>
> ```bat
> rmdir /s /q logs\SuperMimic-GenCoord-G1\<旧时间戳>
> ```

**想把这次调试上传**（可选，调试一般不需要）：

```bat
.venv\Scripts\wandb.exe sync logs\wandb\offline-run-20261208_025244-v8r40gsi
```

> 上传要先 `wandb login`，并且 `~/.config/wandb/settings` 里的 `base_url` 必须是你能
> 访问的那个服务器——本机当前写的是 `https://forge.coreweave.com/wandb`。

---

## 6. 自定义一个调试配置

`Run → Edit Configurations → 选中配置 → 左上角复制图标 → 改名`。

### 6.1 要调试 learner（让 `update()` 真的被调用）

把 Parameters 改成：

```
SuperMimic-GenCoord-G1 --num-envs 512 --motion-file assets\motions\standing_synthetic.npz --runner.max-iterations 4 --runner.log-interval 1
```

512 环境每 20 步学一次，4 轮足够在 `supermimic_runner.py:619` 和 `623` 停下来。

### 6.2 环境变量不要删

每个配置的 **Environment variables** 里有 6 项，**一个都别删**：

| 变量 | 作用 |
| --- | --- |
| `PYTHONPATH` | 覆盖 Anaconda 的污染，指向项目 src + mjlab src |
| `CXX` | `cl.exe` 全路径（万一下次开着 dynamo） |
| `INCLUDE` / `LIB` / `LIBPATH` | MSVC 环境（同上） |
| `MUJOCO_GL=disable` | 仅测试配置，与 CI 一致 |
| `TORCHDYNAMO_DISABLE=1` | 仅 DEBUG 配置，保证断点有效 |
| `WANDB_MODE=offline` | 仅 `train (DEBUG, …)`，免登录免联网（见 §5.4） |
| `WANDB_DIR` / `PYTHONUNBUFFERED` | 离线 run 落 `logs\wandb\`；日志即时刷出 |

新建配置时如果没带上这些，八成会报 `numpy._core._multiarray_umath` 或 `C1083: omp.h`。

### 6.3 换真实 motion 数据

现在用的是我生成的 120 帧静止片段（只能证明管线通）。换真数据两种方式：

- **有 W&B 权限**：先 `wandb login`，然后**删掉** `--motion-file` 参数，走默认 registry
- **有本地文件**：`--motion-file "D:\data\*.npz"`（支持 glob，多文件自动拼接）

文件格式（mjlab 契约，缺一项就报错）：

```
root_pos_w (T,3)   root_quat_w (T,4, wxyz)   root_lin_vel_w (T,3)   root_ang_vel_w (T,3)
joint_pos (T,29)   joint_vel (T,29)   joint_names (29,)   fps 标量
```

`joint_names` 必须是 G1 那 29 个关节且**顺序完全一致**，否则 loader 报：

```
motion joints [...] are not the robot's [...]
```

顺序取自 `mjlab_research\src\mjlab\asset_zoo\robots\unitree_g1\xmls\g1.xml`。

---

## 7. 调试 `play.py` / `benchmark.py`

这两个配置现在参数是占位的，**直接 Debug 会失败**。两步准备：

1. **登录 W&B**（它们用 `wandb.Api()` 拉模型）
   ```
   .venv\Scripts\python.exe -m wandb login
   ```
2. 把 `--wandb-path REPLACE_ME/entity/project/run_id` 换成真实 run

改法：`Run → Edit Configurations → 选 play → Parameters`。

> 调试建议保持 `--viewer viser`，它会打印一个本地端口，浏览器打开即可看。`--viewer native` 需要显示窗口。

---

## 8. 症状对照表

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| 断点是**灰色空心**圆点 | 该行不是可执行语句（注释/空行/docstring） | 移到函数体第一行 |
| 断点设了但不停（compile 过的函数） | dynamo 缓存了计算图 | 换 `DEBUG` 配置 |
| 启动即 `numpy._core._multiarray_umath` | `PYTHONPATH` 被 Anaconda 覆盖 | 用 `.run` 配置，别建裸配置 |
| `ModuleNotFoundError: supermimic` | 解释器选错 | `Settings → Python Interpreter` 选 `Python 3.13 (supermimic)` |
| `WM/Policy Learning time: 0.000s` | 环境数太少没触发学习 | 调高 `--num-envs`（§6.1） |
| `C1083: omp.h` | dynamo 开着但缺 MSVC 变量 | 用 `.run` 配置（已内置） |
| 下拉框没有这些配置 | PyCharm 没重扫 `.run/` | Reload All from Disk 或重启 |
| 停在断点后单步极慢 | Warp 首次编译 kernel | 等一次，之后有缓存 |
| `No API key configured` | online 模式下没登录 | DEBUG 配置是 offline，不该出现；出现了说明 `WANDB_MODE` 被删了（§5.4） |
| 想看 GPU 张量内容 | 张量在 `cuda:0` | Variables 面板展开，或 `Alt+F8` 输入 `x.cpu()` |

---

## 9. 调试完的回归

```bat
set PYTHONPATH=E:\EmbodiedAI\supermimic\src;E:\EmbodiedAI\mjlab_research\src
.venv\Scripts\python.exe -m pytest -q
```

**期望** `229 passed`。

这条不带 `TORCHDYNAMO_DISABLE`，所以覆盖 compile 路径。若出现 **1 个** failed（`test_env_update_goals_against_real_representation`），是当前 shell 缺 MSVC 变量，用 PyCharm 的 `pytest (all)` 配置跑即可。
