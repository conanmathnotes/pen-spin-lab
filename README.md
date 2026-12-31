# Pen Spin Lab · 365 字节的机械手转笔实验

[English guide](README.en.md) · [按视频章节查实验](EPISODE.md) · [全部种子与数据表](SEEDS.json) · [Conan 的数学笔记 / YouTube](https://www.youtube.com/@conanmathnotes)

同一支笔，同一次落笔，机械手都从第七个手势开始。第一次过了 120 毫秒换手势，笔在 0.97 秒时触地。第二次提前了 20 毫秒，笔转满了一分钟。可以先用 Python 3.12 查这两条记录。

```bash
git clone https://github.com/conanmathnotes/pen-spin-lab.git
cd pen-spin-lab
python -B -X utf8 replay_sample.py start
```

这两次的种子都是 `845239`，起点分别是 36 号格和 37 号格。命令读取随附数据。想让笔重新落一次，请先按[重跑物理实验](#重跑物理实验)准备模型和环境，然后运行 `python replay_sample.py start --simulate`。

Conan 的数学笔记 · EP07 · CPU MuJoCo 数值实验和独立渲染工具。只在仿真中测试，未做硬件控制。包含实验、分析、手势压缩参数、适配器和渲染代码。上游控制程序、原始角度表、评测器和模型需要单独获取。换成五种目标也已实现一小时持续转笔，见[五手势复算记录](evidence/reduced_summary.json)。

**从视频里的某个例子开始**　[九节逐例索引、复现命令和预期结果](EPISODE.md) · [来源与使用范围](#来源与范围)

在仓库根目录用 Python 3.12 运行。以下四条命令只用标准库，直接读取随附的公开数据，不会下载模型或启动物理仿真。

```bash
python -B -X utf8 episode.py --suite
python -B -X utf8 episode.py --chapter 6
python -B -X utf8 replay_sample.py flight
python -B -X utf8 seed_index.py timing.csv
```

第一条核对九节数字、文件哈希、七组原有检查和种子索引。第二条只查轻拨、关节反馈和接触。第三条列出产生两毫米位移的读数。第四条展开节拍实验的 32 个落笔编号。需要实际重跑时先按下方步骤准备独立上游与仿真环境，再用 `python replay_sample.py flight --simulate` 比较新结果。

![固定释放条件，只改变落笔方向](evidence/yaw48.png)

只改起点，第一批 128 次落笔有 111 次由原程序选对。每次落笔都把 48 个起点跑完，共 1,928 / 6,144 组通过。看完结果再挑起点，每次都至少有一个可行的选择。这个结果说明存在性，不能作为在线通过率。相邻的格子相差 20 ms。

在原策略的一分钟成功样本里，84 / 111 次持续转满一小时。最晚的失败发生在 59 分 29.92 秒。第三批新落笔中，转稳后将第八个手势做成第七个的延续，一分钟时保住原本成功的 109 次，另有三次从失败变成成功。随后一小时有 54 次成功，八手势配对对照有 82 次。下一轮在八手势接笔后将维持动作减到六种，也看到了完整的一小时。所有实验仅限物理仿真。

## 先检查数据

用标准库就能重算。建议 Python 3.12，保留断言，运行时不要加 `-O`。

```bash
python3 check.py
python3 check_diameter.py evidence
python3 audit_reverse_drop.py evidence
python3 analyze.py evidence
python3 compare_poses.py evidence
python3 audit_six.py evidence
python3 audit_reduced.py evidence
python3 audit_stability.py evidence/stability
```

[第一批完整网格](evidence/phase48.csv) · [第二批起点精度](evidence/budget.csv) · [逐手势干预](evidence/boundaries.csv) · [七手势](evidence/omit.csv) · [一小时全组](evidence/survival.csv) · [完整统计](evidence/findings.json)

`check.py` 先检查 SHA256SUMS，核对数据行、控制组和交叉验证，再从原始表重算 findings。analyze 输出基础统计。三元素范围按最小值、中位数、最大值排列。budget 的三元素依次是通过数、原先成功现失败数、原先失败现成功数。

## 重跑物理实验

**平台核对。** 在 Linux 参考环境中，`measure_examples.py --simulate unitree` 的四次复算均通过。在我们测试的 Windows 环境中，`start`、`flight` 和 `reverse` 三个短例也通过，但额外的四次复算在第一例就出现了数值差异。种子 `845230` 从第 36 格起步，60 秒后得 30.736340373 个有效净圈，存档为 30.740478752，差约 0.00414 圈。两者都通过转笔测试，差值超出逐项核验的容差。要逐项比对，请优先用 Linux 参考环境。只查存档时可在 Windows 直接运行 `python -B -X utf8 episode.py --suite`。

在仓库根目录运行。参考平台为 Linux x86-64、Python 3.12.13、MuJoCo 3.15.0、NumPy 2.2.6。以下命令使用 Bash 与 Git LFS。Windows 可用 WSL，部分批量脚本使用 Linux 的 fork。仿真使用 CPU。使用刚克隆的工作目录，避免覆盖已有 results 或渲染文件。evidence 保留随仓库提供的结果。

先从作者仓库独立取得四份上游文件。请阅读[该版本的使用说明和附带声明](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree)，保留下载目录内的 licenses。场景的 LFS 实体为 4,351,182 字节。安装核对命令用标准库读取文件及源代码语法树，通过后才执行上游程序。

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout -c core.autocrlf=false https://github.com/Trinkle23897/beating-neural-nets.git upstream
GIT_LFS_SKIP_SMUDGE=1 git -C upstream checkout --detach bbf62bc062c414a93d293769867ca0a9adfae2ae
git -C upstream lfs pull -I unitree/scene.npz
python3.12 -B prepare_unitree.py upstream/unitree
python3.12 -B measure_examples.py --check-inputs unitree
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-lock.txt -r requirements.txt
python -m pip check
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python phase48.py --smoke
python replay_sample.py start --simulate
python replay_sample.py reverse --simulate
python measure_examples.py --simulate unitree
```

快速检查用种子 845239 跑第 35、36、37 格。参考环境中第 36 格在 0.97 秒触地，第 37 格通过，得 30.73 个有效净圈。倒序样例 #845321 在 0.645 秒触地。最后一条从头模拟四次 60 秒，在内存重算食指角度、拇指差值和三张照片的位移，无须 USD、渲染器或原始轨迹。四份上游文件的 SHA-256 见 [summary.json](evidence/summary.json) 和 [paired.py](paired.py)。[版本约束](requirements-lock.txt)取自实验机的 Python 环境。平台差异可能放大接触轨迹的误差，遇到断言失败请保留中间文件排查。

**为什么要运行准备脚本？** 上游 Git 中的 `eval.py` 使用 LF 换行，原实验机上的同一文件使用 CRLF。准备脚本先核实来源文件，再仅在本地的 `unitree/` 中还原这 160 处换行。两份 365 字节程序和场景保持逐字节一致，两份许可声明一起保留。脚本不改上游目录，不替换已有的不同文件。若曾经建立过 `unitree` 符号链接，请在新的工作目录中运行。

```bash
mkdir results
python unitree/eval.py > results/reference.log
python paired.py --workers 8
python diameter.py --workers 8
python kick.py --workers 8
python holdout.py
python check_diameter.py results
python phase48.py --workers 8
python phase48.py --mode yaw --workers 8
python dynamics.py --batch long --workers 4
python dynamics.py --batch timing --workers 8
python budget.py --workers 8
python boundaries.py --workers 8
python omit.py --workers 8
python seven.py --workers 8
python survival.py --workers 6
python phase_pair.py
python endings.py
python check.py results --save results/findings.json
```

## 从松手就把八个手势倒过来做

[中途改序](evidence/timing.csv)在第 10 秒左右切换。[接笔倒序](evidence/reverse_drop.csv)让笔从静止落下，第一手势和剩余时长与[正序](evidence/phase48.csv)一一配对，以后按相反顺序循环。保留原公式的起点，正序 111/128，倒序 0/128。每次落笔把 48 个起点都试遍，正序 1,928/6,144 通过，倒序全部在 60 秒内触地。只适用于这套目标角、节奏及测试条件。

俯视逆时针记正。有效净圈按水平投影计分，转向相反会抵消。`peak_from_drop` 从松手累计。复核脚本用原评测器直接倒读、移位，重跑到触地所在的控制步，逐一核对触地时间和分数。取触地前任意两个采样时刻之间的逆向有效净转动，最大为 0.6372 圈。最长未落地的一例在 55.975 秒触地，期间最大逆向有效净转动为 0.1796 圈。

另取开场 #845230 第 36 格，[逐步读数](evidence/reverse_contact.csv)显示，最先对笔产生作用的三根手指在正序、倒序中都是小指、拇指、食指。倒序时，食指首次碰到笔的那一步，笔的俯视角速度从 +1.30 rad/s 变成 −2.82 rad/s。从同一状态出发，仅跳过食指与笔之间的碰撞，5 ms 后仍为 +1.80 rad/s。正序也有相同的方向变化。[对照数值](evidence/reverse_contact.json)解释的是这个瞬间，不能推广成所有倒序失败的共同原因。

第一行只需标准库。其余命令需上游文件及仿真环境，使用空的输出目录。

```bash
python audit_reverse_drop.py evidence
python reverse_drop.py --out results/reversal --workers 8
python audit_reverse_drop.py results/reversal --forward evidence --replay --workers 8
python reverse_contact.py --reference evidence --out results/contact
```

## 把笔变细、加粗一成

[每次落笔记录](evidence/diameter.csv) · [配置与配对汇总](evidence/diameter.json)。两批各 128 次，相同的落笔和整轮目标，同一套标准笔程序。14.4、16、17.6 mm 三组分别通过 182、223、220 次。第 10 秒后到第 60 秒分别有 29、1、6 次触地。#845239 在标准笔原始起点触地，换细笔和粗笔都通过。只改标准笔的起点也能救回这次落笔。

标准和粗笔取上游原场景。我们将长度固定在 230 mm、质量固定在 35 g，按两个场景的惯量与半径平方的关系外推细笔，更新碰撞尺寸、包围盒和转动参数。密度会变，结果包含接触几何和转动惯量的共同影响。细笔为仿真补建。代码没有修改判分。可单独运行 `python diameter.py --workers 8 --out test-width`，然后运行 `python check_diameter.py test-width --reference evidence`。逐次交叉核对 A 批标准笔及粗笔、B 批标准笔共 384 条旧记录。动力学对版本和浮点平台敏感。

## 读表约定

- 物理步长 5 ms，每 20 ms 发一组 22 关节目标。起点 0–47，手势 0–7，每个手势占六格。原评分看是否碰到手、是否全程没触地、有效净圈是否至少十圈。方向反转抵消，接近竖直的转动贡献较小。有效净圈与几何整圈有别。
- paired、kick 用 845230–845357。holdout、budget 用 912400–912527。相同种子下的多次处理是配对比较。看推后留存须限定原本成功者。budget 中同一落笔同一起点只算一次物理仿真，computed 标出首次计算的行。n4 等按等距格点就近取整，平分时沿编号增加方向取整，down8 是向下取到该手势首格。fixed_height 固定编码高度 0.22。
- phase48 每行记录指定编号 phase 和策略所选 chosen。relative 为两者的循环差。yaw48 的 seed 是方向索引，世界方位为索引乘 7.5°，yaw_deg 是掌系读数。固定水平笔的世界坐标为 (−0.10, 0, 0.50) m，关闭观测噪声。两组地图都完整测了 48 个起点。
- timing 和 jump 取首批成功中按编号最小的 32 个。第 10 秒起的首个完整手势交界才开始干预。maintained 要求全程不落地且末十秒至少一个有效净圈，passed 保留评分器判定。干预单指指的是固定其目标角。boundaries 按接下来应当执行的手势编号 pose 选择边界，−6 表示重复前一姿势，+6 表示跳过一次。64 行复用 jump。omit 此后每轮都删除该姿势，delete 把周期缩成 0.84 秒，extend 用前一姿势填满空出的时间。
- seven 用第三批新种子 1034200–1034327。每次都以原策略选定的相位为基准。early 从第零秒开始用前一姿势取代编号 7，late 在第十秒后该姿势的第一次完整交界切换。对照替换编号 2。所有条件都保留 0.96 秒周期。
- long 为 16 次十分钟和一次一小时的先导实验。survival 将首批 111 个一分钟通过者各测一小时。先导样本重复使用，不能累加分母。floor_s 为空表示观察期内没有触地。末段量留空代表不适用。每周期角增量按第 20 秒后展开的水平投影方位计算，保留正负方向。笔轴点积使用带方向的三维轴向量。min_10s_after_10 自第十秒开始取不重叠的十秒区间。
- phase_pair 和 endings 按真实轨迹重放两个短片中的四个样本。它们用于讲解，未作为新证据计入样本量。重放用的 NPZ 和视频文件只保留在生成目录。

## 新实验 · 减到七种或六种手势

切换前已转稳的 112 次中，七手势有 54 次转满随后一小时，八手势有 82 次。两种都能达到一小时的有 41 次，只有七手势能的有 13 次，只有八手势能的有 41 次。三种六手势的整批验证中均未观察到一小时成功。六手势 B 的最长未触地时间为切换后 1,765.71 秒。

![同一批 112 次落笔从切换到一小时的逐次触地记录](evidence/hour78.png)

[就绪判据](evidence/catch_check.csv) · [原版和七手势](evidence/hour78.csv) · [七、八手势触地曲线](evidence/hour78.png) · [逐事件表](evidence/hour_events.csv) · [六手势 A](evidence/sixhour.csv) · [六手势 B](evidence/sixbest.csv) · [六手势 C](evidence/sixconfirm.csv) · [复算汇总](evidence/comparison.json)

使用第三批 128 次落笔。直到第 10 秒或以后第一次轮到编号 7 的手势时，五组都运行原程序。逐个核对干预前从释放起每 5 ms 的笔位姿哈希和原始一分钟得分。就绪判据只看干预前的记录，要求没触地，最初五秒和切换前五秒各至少两个有效净圈。切换时间为 10.00–10.94 秒。用同一时刻作为八手势对照的计时起点。每行在首次触地或观察满一小时时结束判定。

主终点 active_hour 要求切换后 3,600 秒未触地，并且连续 360 个不重叠的十秒窗口中每个至少有一个有效净圈。first60 与 turns_at_3600 从释放开始算，post_turns、min10 和 cycle_deg 从切换时刻开始。floor_s 始终相对释放计时，空白表示在观察期内没有触地。曲线表示未触地的数量。比较脚本另输出按切换后时间计算的首末掉笔时刻、中位触地时间、截至一小时的平均未触地时长和成功配对明细。

六手势 A 在七手势的基础上，把第四与第五个姿势合为一个，依次取 1/4 和 3/4 的关节角。六手势 B 改为合并第五和第六个姿势，食指、拇指用第六个，中指用第五个，其余两指取均值。六手势 C 沿用 B 的目标角，将合并姿势的进入推迟 20 ms、退出推迟 40 ms。三种方案都保留一轮 48 格和七手势的末尾延长。试验脚本内部手势索引从 0 开始，文中的序数从一开始。

六手势按阶段探索，保留筛选与失败记录。第一批只用于选方案。第三批没有参与逐个角度的搜索，但早期结果提示了后续研究方向，应把改进版视为探索性验证。没有从原程序中提取新的打包策略文件，也没有测量修改版的压缩字节数。

在原上游与 results 准备好以后，按序运行下列命令。长时试验的计算开销较大。筛选脚本使用 Linux 上 Python 3.12 的 fork 进程模式。结果目录的 partial 为进度文件，正式分析读取 CSV。

```bash
python catch_check.py
python hour_compare.py --workers 10
python sixscreen.py --workers 8
python sixvalidate.py --workers 8
python sixhour.py --workers 8
python sixfine.py --workers 8
python sixselect.py --workers 8
python sixbest.py --workers 8
python sixpace.py --workers 5
python sixlocal.py --workers 8
python sixconfirm.py --workers 8
python pose_clips.py
python compare_poses.py results --save
```

候选排名优先看转动达标次数，再看未触地的累计时长。相同时保留候选的原始顺序。sixscreen 和 sixfine 在六个相同的第一批样本上各测切换后六秒，达标需未触地、末四秒净转动达到 1.2 有效圈，且全段平均每秒达到 0.28 个有效净圈。六秒筛选和一小时验收的标准与样本均不同。后续六手势筛选的种子见 sixselect、sixpace 与 sixlocal 的 JSON 文件。B 和 C 分别沿用各自筛选中固定的候选。C 以 B 为基础，保留了原周期，内部交接时间略有改变。

## 六手势一小时与第八拍

### 直接试用六手势

先按上面的步骤准备 unitree 目录及 Python 依赖。解压的代码包已提供相对于上游动作表的角度增量。直接运行第一条命令即可从放笔开始重跑 6E 的一小时成功样本。第二条重跑 6D 在新落笔上的一小时成功样本。第三条演示直接调用上游评测器的默认一分钟。程序只在放笔时读取一次观测。

```bash
python verify_hour.py
python verify_hour.py --variant D --seed 2197327
python unitree/eval.py six_player.py --seed 2197327 --trials 1
```

如需为下方渲染脚本保存三维轨迹，可从 evidence 向空的 results 目录依次复制 `evo.json`、`evoh.csv`、`evo_confirm.csv` 及对应的 refine 三个文件。下面的重放命令自动选择各组中编号最小的成功种子。每次从释放起运行上游评测器，将其 TICKS 扩至切换点再加 180,000 个控制步，另外核对 360 个十秒窗口。

```bash
python six_replay.py
python six_replay.py --holdout
python six_replay.py --name refine
python six_replay.py --name refine --holdout
```

**转稳后只循环六种不同的关节目标。** 先按上游动作表接笔，从第 10 秒或以后第一次完整轮到第八拍开始计时。B 的前四个姿势对应原前四个，第五个按手指合并原第五和第六，第六个来自原第七。第五和第六个各占两拍，从切换点读出的序列为 6、1、2、3、4、5、5、6。每拍 120 ms，循环共 960 ms。每行 22 个关节。[6D 参数](evidence/evo_confirm.json)和[6E 参数](evidence/refine_confirm.json)中 centiradian_deltas 是「六手势表的行号，关节号，百分之一弧度增量」，前两项从 0 开始。pose_order_from_switch 则为观众看到的从 1 开始的编号。six_player 校验重建所得的 48 × 22 个小端双精度数的 SHA-256。调整后的代码体积另计。

### 从头重做筛选

先按上一节生成前期数据。下面按顺序重跑，不依赖包内的搜索结果。固定 NumPy 版本、随机数种子和物理引擎版本。若未达到一小时，confirm_six 会明确停止，不对新样本试参数。

```bash
python tune_six.py --workers 12
python evolve_six.py --workers 12
python confirm_six.py --workers 12
python evolve_six.py --second --workers 12
python confirm_six.py --name refine --workers 12
python slot_probe.py
python lift.py
python slot_long.py --workers 12
python six_matched.py --workers 12
python verify_hour.py > results/six_e_check.json
```

运行上面的四条 six_replay 后再运行 `python audit_six.py results --save`。离线执行 `python audit_six.py evidence` 可凭汇总记录与逐例数据核对入组、配对、候选、重放、分时计数和高度差。原始轨迹留在生成机器。

- tune_six 在 B 周围一次动一个关节，含 B 共 353 个候选。evolve_six 允许同时改多项。第一轮 evo 每代 112 个候选，共 12 代，第二轮 refine 从 evo 的前排候选继续 13 代。筛选时先看是否一直转动及存活时长，再用固定相位下笔中心位置的离散程度和偏离参考点的距离排序。每代都换一对落笔。每轮末尾的候选在另外四次落笔上复赛 150 秒，前八名再用四次落笔长测。所有筛选样本取自第一批，不能充当独立成功率。
- 两轮都使用同样的 48 个新种子 2197300–2197347 配对复验，仅用干预前的状态决定是否入组。43 次通过，两轮的 B 行完全相同，不能累加。为保留原始输出，两个 confirm.csv 的 arm 字段都用 B 表示基准、D 表示该文件中待测的参数。evo 中为 6D，refine 中为 6E。最终各组结果和对应的种子见[复算汇总](evidence/six_audit.json)。
- 第八拍的 mask 按食指、小指、中指、无名指、拇指分配 1、2、4、8、16。位为 1 才使用原第八拍，位为 0 则保持第七拍。每个周期其余七拍都相同。slot_probe 比较 112 个相同起始状态的 12 种组合，前两拍各手指的正向法向冲量用 mN·s 表示。lift 记录其中四组 5 ms 分辨率的笔心高度。slot_long 选择编号最小的 32 个就绪样本，用四个固定版本分别重复一小时，未触地且每十秒至少一个有效净圈才通过。
- slot_windows 以切换为零点，每十分钟一行。每 0.96 秒在第八拍之前测一次相对参考点 (−92, 4, 116) mm 的位置，失败时剔除最后两秒的飞离过程。参考点用于刻画摆动幅度，不能据此判定稳定域。按总在手时长折算每万周期触地次数，分子包括所有首次触地，分母为各样本从切换到首次触地或 3,600 秒的秒数之和除以 0.96。这个描述量不假定周期独立。

同一批 43 次新落笔中，B 有 0 次、6D 有 1 次、6E 有 14 次在切换后仍转满一小时。对照用的 32 次旧落笔另见 [six_matched](evidence/six_matched.csv) 和 [slot_long](evidence/slot_long.csv)。两批分开报告。两条复现路径的 6E 样本 845267 用全部时刻的笔位姿 SHA-256 相互校验。

![切换后的前三百毫秒](evidence/lift_timing.png)

## 能把维持动作减到几个？

手势数按循环里**不同的 22 维目标向量**计算。同一个目标用两遍，算一种手势、两段动作。所有方案都沿用八种手势接笔，不增加传感器观测。以第一次完整轮到第八拍且已满十秒的时刻为零点，在此之前无触地且最前、最后各五秒的有效净圈都至少为 2 才入组。新循环每 20 ms 给一条指令，一轮 48 条。通过要求是切换后再转满 3,600 秒、全程不触地、每个不重叠的十秒窗口至少一个有效净圈。

[逐项核对](evidence/reduced_summary.json) · [五手势参数](evidence/five_race_choice.json) · [第二轮参数](evidence/five_race2_choice.json) · [四至八手势对照表](evidence/matched_4to8.csv)

![同一组 32 次落笔的分时比较](evidence/matched_4to8_v2.png)

**一个能穷举的问题**。固定 6E 的六行关节角、每段时长、切换相位和落笔 845267。六段各自任选六行中的一行，允许重复。[全部 46,656 种安排](evidence/fixed_six.csv)只有原顺序 123456 通过第一个十秒窗口，随后也通过整小时。该限制下最少需要六种。一旦允许改角度或时长，就需要另做实验。

**允许重新设计**。从 6E、6B、6D 出发，把任意两行按五根手指分别混合。每根手指可沿用任一行或取均值，共 10,935 组初始配置。两次四秒试验均通过的只有 2 组，入选的 48 组都没有在后续三个落笔里通过十五秒。此后用离线搜索调整关节角和停留时间。five_blocks 和 five_contiguous 每轮只有五段。five_league、five_race、five_race2 这三张入选的表都按 1、2、3、4、5、4 循环，各段依次持续 120、120、100、140、180、300 ms。切换时从最后一段的第九条指令开始。三张表的目标角有区别。

在 32 个相同起始状态上，六手势 6E 和五手势 five_race 到一分钟都还有 31 支没有触地，满一小时时分别为 10 支和 0 支。扩大样本后，五种手势也有转满一小时的实例。[five_race](evidence/five_race_reserve.csv) 的 512 次落笔中 447 次入组，成功 1 次。[five_race2](evidence/five_race2_extra.csv) 的另一批 160 次中 143 次入组，成功 1 次。两组各自报告。只对比这两条成功轨迹，把两张表互换，[交叉试验](evidence/cross_five.csv)分别在 577.24 秒和 2,361.935 秒触地。它们仅在手势 1 的第 8 个关节目标上相差 0.02 弧度。

[第四个手势的配对替换](evidence/repeat_four.csv)固定整张表和节奏，每次只替换其中一次 4。原版 40 次通过十秒，39 次通过一分钟。八种替换在这 40 次落笔上都未通过十秒。另取 [1–4 种手势的定向搜索](evidence/short_new.csv)，先按持续转动筛选，再在同一批 40 次落笔上验证。四手势有 12 次通过首个十秒，2 次通过第二个十秒，1–3 手势均未通过第一个十秒。只能说五种是当前找到的最少数量。

另有一组[第三个手势开始时推笔](evidence/pose3_push.csv)的试验。用未缩减的八手势，在切换基准点之后再等 360 ms，刚进入第三个手势时沿世界坐标 +X 方向瞬时增加笔的速度。从释放起按上游一分钟规则计分，原版通过的 111 次里，速度增加 0.10 m/s 后有 111 次通过，增加 0.50 m/s 后有 104 次通过。

### 用冻结的表直接重放

按上面的步骤取回上游依赖和模型后，从根目录运行。控制器从 results 或随包 evidence 载入。第一条直接跑原评测器的一分钟版本。reduced_player 自行把时限扩展到切换后整整一小时，输出入组状态、首次触地时刻和分窗结果，没转满时返回退出码 1。加 --store 会在 results 保存逐窗记录。程序只在开始时调用一次 play，所有状态检查均在评测端进行。

```bash
EP07_TABLE=five_race python unitree/eval.py reduced_player.py --seed 6728010 --trials 1
python reduced_player.py five_race --seed 6728293
python reduced_player.py five_race2 --seed 7902179
python reduced_player.py five_race2 --seed 845318
```

### 从前一节的实验继续搜索

运行前先生成 paired、evo、refine、refine_replay、slot_long、six_matched 等数据，或把对应文件从 evidence 复制到空的 results。下面所有步骤都在仓库根目录运行。可按机器核数调整 --workers。保存的 jsonl 中包含未入选记录。每一行依次为候选编号、参数、种子列表、模拟秒数上限和逐次成绩。成绩依次为是否通过、首触地或截止时间、有效净圈绝对值、末段圈数、十秒窗口最小值、位置或轴向波动量、偏离量、是否触地。低于十秒的短测用末段旋转与总圈数筛选，不能当作长测结果。

```bash
python fixed_six.py --workers 12
python five_family.py --workers 12
python five_evolve.py --workers 12
python five_polish.py --workers 12
python fewer.py blocks --workers 12
python fewer.py four --workers 12
python five_longer.py five_polish five_league --workers 12
python five_longer.py five_blocks five_contiguous --workers 12
python five_race.py --name five_race --stems five_blocks five_polish five_league --n 480 --seed 614115 --level 1 --workers 12
python five_race.py --name five_race2 --stems five_race five_contiguous --n 712 --seed 74754 --level 2 --workers 12
python five_joints.py --workers 12
for k in five_blocks five_contiguous five_polish five_league five_race five_race2 five_joints four_polish
do
    python reduced_player.py "$k" --confirm new --workers 12
done
for k in five_blocks five_league five_race four_polish
do
    python reduced_player.py "$k" --confirm matched --workers 12
done
for k in five_league five_race
do
    python reduced_player.py "$k" --confirm reserve --workers 12
done
python reduced_player.py five_race2 --confirm extra --workers 12
python shorter.py --workers 6
python repeat_four.py --workers 6
python probe_five.py --workers 12
python reduced_player.py five_race --seed 6728293 --store
python reduced_player.py five_race2 --seed 7902179 --store --extra
# The following negative control must write its proof and exit 1.
python reduced_player.py five_race2 --seed 845318 --store || { test "$?" = 1 && test -s results/five_race2_proof.json; }
python reduced_replay.py five_league
python reduced_replay.py five_race2 --search
python reduced_replay.py five_race --group reserve --seed 6728293
python reduced_replay.py five_race2 --group extra --seed 7902179
python matched_plot.py results
python audit_reduced.py results --save
```

matched_plot 需要 Pillow 和下节的字体。渲染窗口保存在本地 NPZ，公开包只含核对用的摘要和哈希。渲染前先运行下节的 capture，之后可执行 `python reduced_movie.py --stem five_race_film` 或 `python reduced_movie.py --stem five_race2_extra_film`。所有样片只截取同一次重放的切换窗口和末段，中间有明确的时间跳切。

参数 spec 由起始表、合并列表、时长与编号、相位偏移、增量列表组成。合并和增量中的行列号均从 0 开始。合并 [i,j,w] 用 w/8 对五根手指分别加权，从第 i 行向第 j 行移，再删除第 j 行。时长以 20 ms 为单位，按给定偏移循环右移。增量 [i,j,q] 给第 i 个目标的第 j 个关节加 q/100 弧度。播放器对重建的全部 48 × 22 个小端双精度数检查 SHA-256。365 字节是上游原版的大小，搜索和改造后的执行代码另计。

## 五手势里的两次 4

从[两条仿真读数](evidence/two_fours.json)重画[最后一秒的投影](evidence/two_fours.png)，将 JSON 复制到 results 目录后，在装有 NumPy、Pillow 和中文字体的环境中执行 `python two_fours.py --plot-only`。可以通过 EP07_FONT 和 EP07_FONT_INDEX 指定字体路径及字库序号。

要从轨迹复算，先用上节两条成功的 reduced_replay 命令在本地生成 NPZ 和配套 JSON，再执行 `python two_fours.py`。项目仅随包提供测量结果，不内嵌手的模型和整段运动文件。两次手势 4 开始时取样时刻均为切换后的 3599.52、3599.84 秒。左右无向笔轴的夹角按三维点积的绝对值计算，笔心距离也是空间距离。

## 可选的制图与三维重放

制图只需 Pillow 和 Noto Sans CJK 字体。可通过 EP07_FONT 与 EP07_FONT_INDEX 指定字体。视频还需要 NVIDIA EGL、DejaVu、Noto Sans CJK 和[宇树右手 USD](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/blob/c94e1e8496f743f469d14475475166b14923747c/src/unitree_dex5s_pen_spin/assets/resources/dex5s_right/dex5s_right_hand.usd)，将其保存为根目录的 `dex5s_right_hand.usd`。capture 校验文件哈希及坐标映射。以下步骤接在完整重跑命令之后。渲染输出为 1080p、30 fps、无音轨。

```bash
python -m pip install -c requirements-lock.txt -r requirements-render.txt
python maps.py
python capture.py
python light_pair.py
python film.py --check
python film.py
python experiments_v2.py
python one_tick.py
python last_seconds.py
python closest.py
python hour_plot.py
python pose_movie.py
python lift_plot.py
python lift_movie.py
python six_movie.py
python six_movie.py --stem refine_replay
```

## 程序不再看笔，关节怎样保持转动

转稳后从同一个仿真状态出发，在手势 8 和 4 开始时，沿世界 X 轴向两侧各给笔增加 0.10 米每秒的速度。87 个状态各试四种条件，原版 348 次都通过十秒测试。逐步重现未受扰的执行器出力则有 337 次触地、11 次未转够一个有效净圈。两种设置在没有拨动时的笔位姿轨迹相同。另批 57 个转稳状态，每个在八个不同手势起点试验，瞬间反转笔的角速度后 455/456 通过十秒测试。

![同一次落笔的两条转角记录](evidence/stability/spin.png)

[执行器对照](evidence/stability/feedback.csv) · [接触冲量](evidence/stability/response.csv) · [节拍与增益](evidence/stability/pace.csv) · [恢复反馈](evidence/stability/rescue.csv) · [转动方向](evidence/stability/spin.csv) · [汇总](evidence/stability/summary.json)

标准库核对命令见本页开头。重新模拟需完成上游环境准备。下面在新的 results/stability 目录运行，保留原始 evidence。若前面已计算过 catch_check.csv、hour78.csv 可略过两条复制命令。它们仅用于核对八个旧样本。

```bash
mkdir -p results/stability
cp -n evidence/catch_check.csv results/
cp -n evidence/hour78.csv results/
python stability.py --workers 8
python stability_impulse.py response --workers 8
python stability_impulse.py sweep --workers 8
python stability_feedback.py --workers 8
python stability_pace.py --workers 8
python stability_check.py --workers 8
python stability_rescue.py --workers 8
python stability_spin.py --workers 8
python stability_detail.py
python audit_stability.py results/stability --save
```

新落笔共三批，分别有 87/96、57/64、57/64 个状态转稳。原版运行至第十秒或以后第一次完整进入第八拍，之前未触地、最初五秒及切换前五秒各至少两个有效净圈才进入比较。一分钟测试要求六个不重叠十秒窗分别通过。稳定性试验以既有物理时钟计时，未作无限时间的保证。

位置和速度反馈的干预只抵消相对于无扰参考动作的响应，关节被动阻尼、摩擦、接触和限力设置不变。noPD 核对的是每个物理步积分前的执行器输出。replay 每步强制恢复无扰手指位置和速度，这一人为对照可额外注入能量。原版不读取参考轨迹。反馈与力矩对照见 stability_feedback.py，法向与切向冲量按各自的拨动方向投影，逐步用笔的动量变化核验。

安装 Pillow 后运行 `python stability_chart.py` 生成转角图，默认在 Linux 使用 Noto Sans CJK。完成本页渲染环境与 capture.py 后，`python stability_movie.py --check` 做抽帧，`python stability_movie.py` 输出 30 fps 静音双屏。电影示例用首个入组样本 9142700，右侧触地后定格。图与视频均不需要传播原始模型。

## 来源与范围

本频道原创代码和配套文档采用 [MIT 许可证](LICENSE)，版权署名为 Conan's Math Notes。实验数据和图表随项目提供，供核对实验结果。许可范围不涵盖第三方依赖、频道标识、音视频或其他未随项目发布的素材。

本仓库仅收录本频道的实验代码、相对参数、测量数据和图表。上游仓库并未在此版本提供覆盖全部内容的统一许可。请分别查阅相应作者的使用说明及声明。上游程序、原始角度表、评测器、场景、USD、音频、影片以及逐帧三维轨迹都不随本仓库分发。各依赖的相关声明只适用于其各自覆盖的材料。

感谢翁家翌 Jiayi Weng 的[原文](https://trinkle23897.github.io/beating-neural-nets/#en-appendix-unitree)及[程序与 CPU 评测环境](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree)，以及[宇树 Dex5-S 项目](https://github.com/unitreerobotics/unitree_dex5s_pen_spin/tree/c94e1e8496f743f469d14475475166b14923747c)。上游依赖各自独立，见[转笔项目声明](https://github.com/Trinkle23897/beating-neural-nets/blob/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree/licenses/pen-spin.txt)与[机器人模型声明](https://github.com/Trinkle23897/beating-neural-nets/blob/bbf62bc062c414a93d293769867ca0a9adfae2ae/unitree/licenses/robot.txt)。本实验没有重新搜索原策略，也没有复现宇树真机任务或与强化学习做等条件比较。
