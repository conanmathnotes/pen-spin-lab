# 按视频里的例子复现转笔实验

先选一处你想检验的结论。例如片中只拨了笔，右手大拇指怎么会比左手早十毫秒碰到笔？

```bash
python -B -X utf8 episode.py --chapter 6
python -B -X utf8 replay_sample.py flight
```

第二条列出相同种子下的两条记录。先比较拨后 20 ms 的两列 `x_mm`，再找 `contacts` 里第一次出现 `thumb` 的行。接触取这一步的起点 `step_from_s`，位置取终点 `elapsed_ms`。每步 5 ms，二者的时刻差了一步。完整数据在 [flight.csv](evidence/stability/flight.csv)。

## 三种验证方式

| 想做的事 | 在仓库根目录执行 | 运行条件 |
| --- | --- | --- |
| 检查九节数字并核对文件、分母、种子和失败记录 | `python -B -X utf8 episode.py --suite` | Python 3.12 标准库。末行应为 `PASS` |
| 查单节、单例或实际种子 | `python -B -X utf8 episode.py --chapter 8`、`python replay_sample.py fixed`、`python seed_index.py five_race_reserve.csv` | 只读随附表格。省略例名可查看全部示例的预期行 |
| 从公开程序和模型重新放笔 | 完成 [CPU 环境准备](README.md#重跑物理实验) 后执行 `python replay_sample.py flight --simulate` 或 `python measure_examples.py --simulate unitree` | Linux x86-64 参考环境。例子在内存中运行，逐项核对指定读数。完整批次另按 README 分节执行 |

多组仿真共用一个初始状态，比较时保留同一落笔编号。起始格和数组索引从 0 算，视频中的手势从 1 算。一个控制步为 20 ms，每个控制步含四个物理步。原版一轮 48 步，耗时 960 ms。圈数按指定时间段内的有效净转动计算，水平投影很短时贡献更小，反向转动会抵消。单独标为方位角的读数按有记号一端逐步展开。

下表的 S 编号对应片中镜头。例名可直接替换上方 `replay_sample.py flight` 里的 `flight`。样例用于迅速定位现象，整批计数仍以完整表为准。首列章节号也可传给 `--chapter`。

## 1　365 字节怎么够用

| 镜头 | 核对方法 | 预期与边界 |
| --- | --- | --- |
| S001–004 | 片头为 #845230。按[宇树部署程序](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/c94e1e8496f743f469d14475475166b14923747c/src/unitree_dex5s_pen_spin/deploy/policy.py)及[网络定义](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/c94e1e8496f743f469d14475475166b14923747c/src/unitree_dex5s_pen_spin/rl/networks.py)，对 163 → 512 → 256 → 128 → 22 每层计算 (输入数 + 1) × 输出数 | 251,030 个可训练参数。原训练目标为模仿动作，本片测试的是仿真中的接笔与自由旋转。参数个数与文件字节量纲不同 |
| S005–014 | `python measure_examples.py --player unitree/365b.py` 静态查验原始 LF 文件。实际角度行由 [phase48.library](phase48.py) 从外部程序读取。第七手势取从 6 开始每隔 8 个字符的值，其中第 4 个字符为 7 | 文件含行尾 LF 共 365 B，176 个字符占 UTF-8 的 211 B。该关节目标约 −36.8985°。原始动作每秒给 50 × 22 个数，连续 6 行相同。第 9、10 组回到第 1、2 组 |
| S015–023 | [片头读数](evidence/example_readings.json)、[起点表](evidence/phase48.csv)、`episode.phase_example`。角度用掌坐标系的观测，编码高度为 0.25 tanh(4z)，z 为带噪掌系高度 | #845230 在 40.00–40.96 s 转 178.195°。起始相位约 36.1645，先对 48 取余再截尾。顺转 7.5° 到 38，余 80 ms。顺转 90° 到 12。高度上升对应相位后退，未在此测落下的时差 |

`episode.start` 以单位长度的水平投影近似方向项，和 128 次真实选择的整数格逐一比对。临近取整边界要以原程序实际给出的指令序列为准。相位变化不能预言新落笔一定成功。

## 2　固定起点、逐次选择与笔径

| 镜头 | 原始表与入口 | 预期与边界 |
| --- | --- | --- |
| S024–031 | [phase48.csv](evidence/phase48.csv)，`phase48.py`。A 批 128 次各试 48 格 | 碰过手、60 s 内未触地、有效净圈至少 10。固定第 13 格最好，61/128。原程序 111/128。全表 1,928/6,144。事后每行选一个成功格得到的 128/128 只说明存在性 |
| S032–033 | `start`，#845239 的第 36、37 格。[事件表](evidence/phase_pair.json) | 换手势在 120、100 ms，首次触笔均为 265 ms。左侧 0.970 s 触地。右侧 30.732 个有效净圈，末十秒 5.123 圈 |
| S034–037 | `diameter`，例子沿用 #845239。整批见 [diameter.csv](evidence/diameter.csv) 和 [模型参数](evidence/diameter.json) | A、B 合计 256 组配对，14.4、16、17.6 mm 分别过 182、223、220 次。长度 230 mm、质量 35 g，密度和惯量随直径改变。细笔为仿真补建。三组都用标准笔程序 |

## 3　把八个手势倒过来做

S038–041 使用 `reverse`，[reverse_drop.csv](evidence/reverse_drop.csv) 与正序表一一配对。保留第一手势及其剩余时长，从松手开始倒序。6,144 格全部在 60 s 内触地，最晚 55.975 s。#845321 第 34 格向反方向短暂转到 0.637 个有效净圈，0.645 s 触地。这个结论只覆盖这套目标角、节奏与这些起点。[倒序核查](audit_reverse_drop.py) 另有 `--replay` 可逐条重跑。

## 4　手势做得更快或更慢

S042–046 使用 `tempo`，例子为 #845230。取 A 批一分钟过关者中编号最小的 32 个，在第十秒起的首个完整手势交界换速。[timing.csv](evidence/timing.csv) 中 `maintained` 要求从松手到 60 s 未触地且末十秒至少一个有效净圈。只在维持成功者中，逐支用末十秒净圈除以原版同一支的读数，再取中位数。

| 每手势 | 仍在转 | 中位速率比 |
| --- | --- | --- |
| 100 ms | 20/32 | 1.198 |
| 80 ms | 0/32，全部触地 | 无可比样本 |
| 160 ms | 32/32 | 0.749 |

食指的 28.063° 和 33.262° 来自片头原始动作 80、120 ms 的两个时刻。它们说明响应需要时间，不能单独解释全部失手。

## 5　转满一小时

S047–052 使用 `hour`。按 [survival.csv](evidence/survival.csv) 从松手开始计时。A 批一分钟过关的 111 支里，84 支达到 3,600 s。#845296 在 3,569.92 s 触地，余 30.08 s。#845230 转过 1,855.34 个有效净圈。观察结束时尚未掉落只能给出时长下界。

## 6　拨笔、关节反馈和接触

| 镜头 | 核对方法 | 预期与边界 |
| --- | --- | --- |
| S053–054 | `episode.contact` 计算同向累加的假设 | 每圈 0.1 mm × 1,800 圈 = 18 cm。只用于估算 |
| S055–058 | [kick.csv](evidence/kick.csv)，`measure_examples.py --simulate unitree`。第十秒对世界 X 方向加 0.10 m/s | 原本过关的 111 支仍都过关。#845233 在 11.06 s 的拇指关节差为 1.724° |
| S059–063 | `episode.contact` 中的简化比例和阻尼示意 | 目标 37°，实际 33° 和 27°，误差 4° 和 10°。同角度时，向目标运动越快，阻尼项越大。例子里的系数只为示意 |
| S064–071 | `feedback`，#9142700 第八手势，拨动前后两侧都核对。[feedback.csv](evidence/stability/feedback.csv) 取 normal 和 noPD | 87 个状态 × 手势 8、4 × 两个方向。无拨动的 174 对轨迹散列一致。拨后十秒内不触地且至少一有效净圈，原反馈 348/348，重放出力 0/348，其中 337 触地、11 圈数不足。示例重放侧 1.40 s 触地。replay 另指强制重放手指运动 |
| S072–077 | `flight`，#845230 在 9.620 s 分叉，比较 Δvₓ 为 0 和 +0.10 m/s | 前 20 ms 无接触，右减左为 2 mm。左右拇指首次接触在 +70、+60 ms。+75 ms 的 X 分量差为 −0.0593 mm。这里仅量一个方向 |
| S078–080 | `impulse` 取 #9142700 一例。整批 [response.csv](evidence/stability/response.csv) 各方向有 87 × 8 × 2 个分支。取受拨与对照的冲量差，投影到拨动方向 | 前 20 ms 法向、摩擦分量均值依次为沿杆 +0.009、−3.246，横拨 −4.034、+0.445 mN·s。负值代表抵消拨动 |
| S081–087 | 回到 A 批 111 对。58.10 s 即 10.10 s 后的第 50 个完整周期。在 kick.csv 同时筛 `mm_50 ≤ 8` 和 `deg_50 ≤ 5` | 三维笔心距离及无向笔轴锐角均满足者 54 对，其余 57 对仍通过。#845233 为 8.70 mm、8.54°。继续旋转与两条轨迹重合是不同的要求 |

## 7　省去第八个手势

| 镜头 | 入口 | 预期与边界 |
| --- | --- | --- |
| S088–093 | `omit`，[omit.csv](evidence/omit.csv)。沿用节拍实验的 32 个起点，逐轮省去同一个手势。表中 pose 从 0 起 | 直接删第八个，一轮 840 ms，29/32。延长第七个到 240 ms，一轮 960 ms，32/32。其余七种延长对照均 0/32。#845244 省第六个后没有落地，末十秒仅 0.012 个有效净圈 |
| S094–096 | `pair-hour`，[入组表](evidence/catch_check.csv)、[七八手势对照](evidence/hour78.csv) | C 批 128 次有 112 次就绪。从切换开始计，600 s 时未触地的八、七手势分别 104、105 支。3,600 s 且 360 个十秒窗均达标的分别 82、54 支，双方均过 41 对 |
| S097–099 | `lift`，#1034214。[lift.csv](evidence/lift.csv) 取 mask 31、0 | 切换后 120 ms 高 127.598、119.818 mm。首次到 130 mm 用 135、150 ms，112 对提前量中位数也是 15 ms。此例双方都通过一小时，不能用这一次时间差解释整组掉落数 |

## 8　六种、五种、四种手势

先用八种手势接笔。第十秒或以后第一次完整进入第八手势时切换，要求此前未触地，最初五秒和切换前五秒各至少两个有效净圈。切换后另计 3,600 s，全程不触地，360 个不重叠的十秒窗各至少一个有效净圈。手势数只数不同的 22 维目标。同一目标出现两段仍算一种。

| 镜头 | 入口 | 预期与边界 |
| --- | --- | --- |
| S100–103 | `six-b`，[6B](evidence/sixbest.csv)、[6E 增量](evidence/refine_confirm.json)、[6E 验证](evidence/refine_confirm.csv) | 6B 组合第五、第六手势，食指和拇指用第六，中指用第五，另两指取均值。#1034206 换表后 1,765.71 s 触地。经调角得到 6E，48 个新种子中 43 个就绪，14 个转满。原表的 D 代表该轮候选，在 refine 中对应 6E |
| S104–109 | `fixed`，[fixed_six.csv](evidence/fixed_six.csv)，筛选样例 #845267 | 固定 6E 的六组角度、切入点和 120、120、120、120、240、240 ms。6⁶ = 46,656 种排法，其中 42,661 触地、3,994 圈数不足，只有 123456 通过首个十秒。123454 在 0.415 s 触地 |
| S110–111 | `five-blocks` 和 `five-contiguous` 演示同一个 #4215900。整批见 [第一套](evidence/five_blocks_new.csv)、[第二套](evidence/five_contiguous_new.csv) | 五种目标各用一段，两套都为 0/40。两组使用同一批 40 个就绪起点 |
| S112–119 | [表 A](evidence/five_race_choice.json)、[表 B](evidence/five_race2_choice.json)、[A 扩测](evidence/five_race_reserve.csv)、[B 扩测](evidence/five_race2_extra.csv) | 重调角度和时长后，从手势 1 读为 123454，依次 6、6、5、7、9、15 格。512 次有 447 次就绪，#6728293 成功。另一批 160 次有 143 次就绪，#7902179 成功。各 1 次，不能与固定表合并 |
| S120–121 | `four`，[short_new.csv](evidence/short_new.csv)，固定四种目标后复验 | 40 个就绪起点，最长 #4215946 为 21.675 s，10.33 个有效净圈。尚未证明五种是全局最少 |

以下命令可直接重放已经选好的几张表，无需先完成搜索。完整搜索与所有失败候选的生成顺序见 [六手势](README.md#六手势一小时与第八拍) 和 [缩减目标](README.md#能把维持动作减到几个)。

```bash
python verify_hour.py --variant E --seed 845267
python verify_hour.py --variant E --seed 2197301
python reduced_player.py five_race --seed 6728293
python reduced_player.py five_race2 --seed 7902179
```

第一条是筛选时的成功例，第二条才属于 14/43 的复验。后两条的 `active` 应为真。重放请使用未生成其他候选的干净工作目录，避免已有 results 下的同名参数表参与加载。

## 9　三张照片与证明的条件

| 镜头 | 例子 | 可复查的内容 |
| --- | --- | --- |
| S122–124 | #845239 第 37 格，[三个时刻的标量读数](evidence/example_readings.json) | 40.00、40.96、41.92 s，同一相位。两轮累计顺转 359.240°，首尾笔心三维距离 19.386 mm。每 5 ms 对俯视方位解缠后累加。一小时有 3,750 轮 |
| S125–131 | `episode.toy_step`，独立数学示例 | 状态集取闭区间 [−1,1]，用有理数计算 F(x) = (x+1)/2。对任意区间内 x，设整轮最小间隙为 2−abs(x)，净前进为 (2+x)/4 圈，则间隙至少为 1，前进至少四分之一圈，轮末 F(x) 落在 [0,1]。对每个新状态重复即可归纳。这个例子没有拟合机械手，未证明物理模型存在这样的集合 |
| S132–134 | [上游作者记录](https://trinkle23897.github.io/beating-neural-nets/#en-appendix-unitree)与本项目的 `evolve_six.py`、`five_race.py` | 分清寻找策略和执行策略。这里给出本项目后续压缩搜索的实际代码与失败记录。没有原作者完整的开发历史，无法精确重演最初的 365 字节搜索 |
| S135–137 | `episode.staircase`，楼梯设想 | 给两组示意阶高、踏面深度，只计算每级踏面的中点，未运行机器人爬楼仿真 |
| S138–140 | `episode.phase_example`，同样的算法换输入 | 48 × 90° ÷ 180° = 24 格，48 × 7.5° ÷ 180° = 2 格。从第 36 格出发绕回 12 或前进到 38 |

对真实系统，状态还需要包含所有影响后续演化的手、笔、控制器和仿真器变量。固定相位研究整轮映射，需要对候选集合**每个状态**验证整轮安全、净转动有同一个严格正下界，以及轮末返回集合。有限个落笔即使全通过也不能替代这三项条件。

## 种子与参数从哪里找

[SEEDS.json](SEEDS.json) 列出每一张 CSV 和每个 JSONL 的实际种子集合、行数和有明确 ready 列时的入组列表。区间两端均包含。单个数字代表一个种子。`ordered_shot_seeds` 保留同一行多个成绩的对应次序。JSONL 各行的第三项是按试验顺序排列的落笔编号，详细参数在第二项。不同候选的多次试验不增加独立落笔样本数。

| 批次 | 起止编号 | 用途 |
| --- | --- | --- |
| A | 845230–845357 | 128 次原版、正倒序和原版小时试验。111 个成功起点另用于选表 |
| B | 912400–912527 | 留出验证与笔径配对。A 与 B 各自错配时把相对编号加 37 再对 128 取余 |
| C | 1034200–1034327 | 七八手势及早期六手势，112 个就绪起点 |
| six_confirm | 2197300–2197347 | 两轮调角在相同 43 个就绪起点复验 |
| reduced_new | 4215900–4215947 | 五种、四种及更少手势的 40 个就绪起点 |
| reserve / extra | 6728000–6728511 / 7902100–7902259 | 五手势 A、B 扩测，447 / 143 个就绪起点 |
| feedback / pace / rescue | 9142700–9142795 / 9234600–9234663 / 9315600–9315663 | 分别 87 / 57 / 57 个就绪状态。后两批另做节拍、方向、恢复反馈和反转角速度等实验 |

搜索程序调用 NumPy 的 `default_rng`。下表的数控制候选生成，与上方控制落笔的编号分开。按 [README 的执行顺序](README.md)使用固定 Python、NumPy 和 MuJoCo 版本。表 A 和表 B 的第二轮命令参数尤其要区分。

| 程序或阶段 | 搜索种子 | 其余参数与结果 |
| --- | --- | --- |
| evolve_six 初轮 / 第二轮 | 74825 / 82035 | [evo](evidence/evo.json)、[refine](evidence/refine.json)，12 / 13 代，每代 112 个候选 |
| five_evolve / five_polish | 715042 / 318726 | [进化计划](evidence/five_evolve.json)、[局部调整](evidence/five_polish.json) |
| fewer blocks / fewer four | 520795 / 89451、348038 | [五段](evidence/five_blocks.json)、[四种进化](evidence/four_evolve.json)、[四种调整](evidence/four_polish.json) |
| five_longer 的五种六段 / 五段 | 262815 / 262815 | [five_league](evidence/five_league.json)、[five_contiguous](evidence/five_contiguous.json)，父代池不同 |
| five_race / five_race2 | 614115 / 74754 | 480 个一级、712 个二级候选。A 从 five_blocks、five_polish、five_league 取父代，B 从 five_race、five_contiguous 取父代 |
| shorter | 904169 | [按次保留的搜索记录](evidence/short_search.jsonl) 和 [四种到一种的表](evidence/short_tables.json) |

`yaw48.csv` 的 seed 是无噪声方位索引 0–23，世界方位为索引乘 7.5°。固定六段穷举、逐关节扫描和首轮混合枚举由确定性规则生成，无额外搜索种子。

## 复现差异怎样排查

1. `python -B -X utf8 episode.py --suite` 只检查这份发布目录。哈希出错先排查换行转换、文件缺失、误改和重新生成的输出混进 evidence。校验时保留断言。
2. `python measure_examples.py --check-inputs unitree` 对照上游四个 SHA-256，确认实际场景文件已经取回。若只有小型文本指针，需检查 Git LFS。若脚本变成 CRLF，按 README 的克隆命令重新取 LF。
3. 先跑 `phase48.py --smoke` 和 `replay_sample.py fixed --simulate`，再投入大批量搜索。单例核对会打印预期和实测字段，浮点比较绝对容差为 10⁻⁷，原有实验内部另有更严格的轨迹或控制指令哈希检查。长时接触动力学对平台和浮点运算敏感。保留首次出现差异的种子、参数、软件版本和输出。
4. 全部重跑时将新结果写到 results。不同批次的耗时、并发数、文件写入次序会改变文件哈希。用 README 对应的核查命令复算每一批的新表。冻结数据的校验和只用于检查随附文件的完整性。
