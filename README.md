# git-history-video

把一组本地或远程 Git 仓库变成一条 1920×1080 / 60 fps 的「提交长河」时间线视频：
每条仓库一条轨道，每个有消息提交一个发光点、消息和日志，作者用颜色区分。
这是从个人 Git 历史成片项目整理出来的通用小工具，默认模型是**延后的、纯过去的平均密度缩放**。

![预览合集](examples/previews/contact-sheet.png)

> 示例预览只渲染几秒用于检查；完整成片时长和缩放均可自由配置。

## 特性

- **本地路径或远程 URL** 都可作为仓库源；远程首次读取时自动建立 bare mirror 缓存，支持刷新。
- 默认读取**全部分支/标签/可达提交**，也可按分支名/glob、Git revision range、作者名/邮箱 regex、
  起始/结束时间过滤。
- 可指定任意数量仓库为 **points-only**：只画小事件点，不显示消息/日志/轨道增高，不参与配速和缩放计算。
- 可选去重：按相同消息/主题/提交时间/作者/邮箱等字段组合，全局或仓库内去重。
- **两种可调缩放模型**：`delayed`（默认，纯过去信息的延迟平均密度）和 `predictive`（look-ahead
  quantile 算法，带密度 gamma 与局部微爆发检测）。
- **三个独立步骤**：`collect` → `build` → `render`。
  `collection.json` 保存采集到的 Git 元数据；调作者/时间/去重/points-only 只跑 `build`；
  调模型/参数/标题/时长/预览只用 `dataset.json` 跑 `render`，无需访问 Git 或网络。
- `render` 支持完整视频、任意 `[start,end)` 视频小段、以及指定时间的 PNG 单帧预览。
- 既是命令行 (`git-history-video …` / `python -m git_history_video …`) 也是可导入的 Python 包。

## 安装

需要 Python ≥3.10、Git、`ffmpeg`/`ffprobe` 在 PATH 中，以及 `numpy`、`Pillow`。

```powershell
cd D:\Python\git-history-video
python -m pip install -e .
# 或者不安装，直接在项目里设置：
$env:PYTHONPATH="D:\Python\git-history-video\src"
python -m git_history_video --help
```

默认字体是 Windows 自带 Microsoft YaHei / Bahnschrift / Consolas；可用环境变量
`GIT_HISTORY_VIDEO_FONT_DIR` 指向字体目录。Linux/macOS 上若缺少这些字体，会按 theme.py 中的
DejaVu/Noto/Liberation 回退（字形宽度会略有差异）。

## 命令行：三步流程

### 1. `collect` — 只访问 Git，保存原始提交元数据

```powershell
# 一个本地仓库；默认全部 refs + HEAD（所有分支/标签/历史）
python -m git_history_video collect D:\yourrepo --out data\yourrepo

# 多个来源：本地路径 + 多作者 GitHub URL（同一 URL 只缓存一份 mirror）
python -m git_history_video collect D:\yourrepo D:\Python\git-history-video https://github.com/myworldzycpc/itemframe.git --out data\multi

# 只取 main 分支；或者只取某范围；输出可复用
python -m git_history_video collect D:\yourrepo --branch main --out data\yourrepo-main
python -m git_history_video collect D:\yourrepo --range v1..v2 --out data\yourrepo-range
```

- `--branch NAME` 可重复/逗号分隔，支持 glob（`release/*`）；同时匹配 `refs/heads` 与 `refs/remotes` 的短名。
- `--range A..B` 直接交给 `git rev-list`，与默认全 refs 走法二选一。
- `--cache-dir DIR` 指定远程 bare mirror 位置（默认 `<out>/_clones`）；`--refresh` 在已有缓存上 fetch。
- 输出 `collection.json`：`sources`（来源、URL/路径、选中的 refs、head、计数）+ `commits`
  （hash、parents、作者/提交者姓名邮箱、author/committer 时间、完整 message、subject、repos）。
  同一 hash 被多个来源包含时只存一个 commit，`repos` 记录所有来源。

### 2. `build` — 只读 collection.json，输出规范 dataset.json

```powershell
# 所有提交、所有作者（默认）
python -m git_history_video build data\yourrepo

# 多个 points-only 仓库 + 全局按 相同消息/时间/作者 去重
python -m git_history_video build data\multi --points-only yourrepo,git-history-video --dedupe message,time,author

# 作者 regex + 起止时间（date-only 按 +08:00 解释；until 当天整天包含）
python -m git_history_video build data\multi --out data\multi\yourrepo-summer-dataset.json --author "^myworldzycpc" --since 2024-07-01 --until 2024-08-31
```

- `--author REGEX` / `--exclude-author REGEX`：匹配字符串 `作者名 <邮箱>`；
  `--author` 可重复（逻辑 OR），`exclude` 优先生效。
- `--since` / `--until`：ISO 日期/时间或 epoch 秒；过滤以 committer timestamp 为准；
  naive 时间按 `--timezone-hours`（默认 8）解释。date-only 的 `--until` 包含当天到 23:59:59.999。
- `--points-only name1,name2`：可按来源 `name`、输入路径/URL 或 source id 指定，可指定多个。
- `--dedupe message,time,author`：字段可组合 `message`、`subject`、`time`、`author`
  （作者归一后的身份）、`author_name`、`author_email`。默认 `--dedupe-scope global`，也可 `repo`。
  重复项保留按（提交时间, hash）排序的第一个；`dataset.meta.dedupe.removed` 与
  `removed_hashes_sample` 给出报告。相同 hash 的 Git 对象天然只算一次。
- 作者按**同名或同邮箱（忽略大小写）**归并为 canonical author，保留别名统计；报告
  `repos`、`authors`、`commits`、`stats` 和 `meta`。
- 输出默认 `<data>/dataset.json`，也可 `--out` 指定。**此步完全不需要 Git/网络**。

### 3. `render` — 只读 dataset.json，渲染视频或静帧

```powershell
# 完整片（默认 360 秒）
python -m git_history_video render data\yourrepo\dataset.json --out output\yourrepo.mp4 --duration 360

# 小段：只编码 [3.0, 8.5) 秒；效果状态从 0 秒精确模拟，不是 seek
python -m git_history_video render data\multi\yourrepo-summer-dataset.json --out preview.mp4 --duration 20 --start 3 --end 8.5

# 单帧 PNG 预览（绝对视频秒；--stills 优先于视频渲染）
python -m git_history_video render data\yourrepo\dataset.json --stills "2.5,6.65" --stills-dir preview\frames

# 换模型/参数（示例：旧版预测式模型）
python -m git_history_video render data\adofai\dataset.json --out adofai.mp4 --duration 12 --zoom predictive --max-window-days 3 --lookahead 6 --density-gamma 1.4 --local-band-minutes 60
```

常用选项：
| 选项 | 默认 | 含义 |
|---|---:|---|
| `--duration` | 360 | 整条时间线长度秒；预览也可设短一些但必须 > intro+tail |
| `--start` / `--end` | 0 / 全片 | 编码小段的绝对视频秒区间（左闭右开） |
| `--zoom` | delayed | `delayed` 或 `predictive` |
| `--stills` / `--stills-dir` | — | 指定秒数的 PNG 单帧 |
| `--title` / `--subtitle` | `Git 提交长河` / 自动年份 | 页眉文字 |
| `--timezone-hours` | 8 | 日期尺、滚动日期和月份标签的时区 |
| `--max-visible-labels` | 20 | 极密同秒爆发的渲染安全阀（保留最新 N 条；<0 关闭） |
| `--legend-title` / `--log-template` | 中文 | 图例标题与日志句子；模板可用 `{author}{repo}{subject}{author_email}` |
| `--opt KEY=VALUE` | — | 直接覆盖任意 `TimelineConfig` 字段（值按 JSON 解析），可重复 |

缩放专用便捷选项：`--lookahead N`、`--min-window-days`、`--max-window-days`、
`--moving-average-gaps`、`--gap-winsor-minutes`、`--zoom-in-tau`、`--zoom-out-tau`、
`--previous-visible-margin`、`--previous-visibility-horizon-hours`、
`--density-gamma`、`--local-band-minutes`、`--local-count-lo`、`--local-count-hi`、
`--predictive-zoom-in-sigma`、`--predictive-zoom-out-tau`、`--intro`、`--tail`。

渲染固定为 **1920×1080 / 60 fps / H.264 High yuv420p BT.709 / 无音轨**；
视频时长 = `(end-start)` 秒（完整片时是 `duration` 秒）。当前版本不编码分辨率/帧率切换。

## 两种缩放模型

两者共用 `TimelineConfig` 的 `visible_events_target` / `past_ahead_events`（K，默认 16）、
`min_window_days`（默认 0.00006 天≈5.18 秒）、`max_window_days`（按模型默认）以及事件预算配速
（`event_base`、`gap_extra`、`gap_scale_days`、`burst_extra`、`burst_scale_seconds`，均可调）。

### `delayed`（默认）— 延后的、纯过去信息平均密度

- 目标窗 `W = K × mean(last N 个到达间隔)`，默认 `N=4`（`moving_average_gaps`）。
  每个间隔先 winsorise：单个空档最多按 `gap_winsor_days`（默认 1h）计入平均，
  避免一个多日假期的巨大 outlier 让缩放失灵。
- **不使用任何未来提交**；至少观察到 N 个间隔后才开始计算，否则用上限窗。
- 窗口平滑：缩进 `zoom_in_tau_seconds=0.15s`，放出 `zoom_out_tau_seconds=0.8s`（均为指数时间常数），
  所以连续密集出现几个提交后才逐渐收紧，而不是提前跳到峰值。
- **上一提交可见保护**：等待新提交时窗至少覆盖
  `previous_visible_margin × max(已等待时间, 上一个间隔)`（默认 1.25）；
  只对 `previous_visibility_horizon_days=0.75`（18h）以内的连续段生效。更长空档让旧点自然离场，
  不强行把数日前的大群拉回。
- 纯过去 K 个到达的跨度作为额外的窗口安全上限；`max_window_days` 默认 5 天。
- `zoom_direction_audit` 报告稀疏/密集十分位平均窗口与 px/day、密度-窗口相关系数、
  以及每个到达帧的上一提交可见比例。

### `predictive`（look-ahead 算法）

- 过去 K 个事件跨度与未来 K 个事件跨度取 `min`，从而在峰值到达前预测性放大；
  `predictive_density_gamma`（默认 1.15）使密集跨度进一步收紧。
- 可选局部对称带：统计播放头前后 `±predictive_local_band_days`（默认 ±1h）内有消息事件数，
  在 `predictive_local_count_lo..hi`（默认 6..10）间渐入，`local_window = K×2band/count`，
  与原目标取 min；`predictive_zoom_in_sigma_seconds=0.08` 高斯缩进，
  `predictive_zoom_out_tau_seconds=0.65` 缓出。
- 该模式故意不提供 `delayed` 的上一提交可见保证；`max_window_days` 默认 30 天。

示例审计（生产数据）：`delayed` 的局部密度与窗口负相关约 −0.59，最密 10% 平均窗口约
0.155 天、最疏 10% 约0.93 天；最密时 px/day 约 22 万 vs 最疏约 1,152；
3,307 个 ≤18h 的到达全部把上一提交留在视野内（窗口/上一间隔最小 1.228）。

## Python API

```python
from pathlib import Path
from git_history_video import (
    collect_repositories, build_dataset, write_collection, write_dataset,
    load_dataset, make_renderer, render_video, render_stills,
    TimelineModel, make_timeline_config,
)

# 1) 采集（本地或 URL；默认所有 refs）
collection = collect_repositories(
    ["D:/HTML/yourrepo", "https://github.com/myworldzycpc/itemframe.git"],
    cache_dir="data/_clones",
)
write_collection(collection, "data/demo")            # -> data/demo/collection.json

# 2) 从已保存 collection 构建（可反复调筛选/去重，不重采集）
dataset = build_dataset(
    "data/demo",
    points_only=["yourrepo"],              # 可传多个仓库名
    authors=[r"you|^myworldzycpc"],
    since="2024-01-01", until="2026-12-31",
    dedupe_fields=["message", "time", "author"],     # 可选 "subject"/"author_name"/"author_email"
    dedupe_scope="global",
)
write_dataset(dataset, "data/demo/dataset.json")

# 3) 用现成 dataset 调参数并渲染，不需要再读仓库
cfg = make_timeline_config("delayed", duration=20,
                           moving_average_gaps=6, gap_winsor_minutes=30,
                           zoom_out_tau_seconds=1.2)
renderer = make_renderer(dataset, timeline_config=cfg, title="Git 提交长河")
renderer.render_video(Path("out/demo.mp4"), start_frame=0, end_frame=120)  # 2 秒
# 或者一步封装（start/end 是秒）
render_video(dataset, "out/demo.mp4", start=0, end=4, zoom="delayed", duration=20,
             moving_average_gaps=6, gap_winsor_minutes=30)
# 单帧
render_stills(dataset, [1.0, 3.5], "out/stills", zoom="predictive",
              duration=20, max_window_days=3, lookahead_events=6, density_gamma=1.4)
# 检查缩放窗口（numpy 数组）和审计字典
model = TimelineModel(dataset, make_timeline_config("delayed", 20))
print(model.window_days[::60], model.summary()["zoom_direction_audit"])
```

低层原始数据/构建函数也导出：`load_collection`, `write_collection`, `load_dataset`, `write_dataset`,
`TimelineConfig`, `TimelineModel`, `make_timeline_config`, `make_renderer`。
实现位于 `src/git_history_video/`：
`collect.py`（Git/URL/缓存）、`dataset.py`（筛选、归并、作者、去重）、
`timeline.py`（配速与两种缩放）、`render.py`（逐帧状态、文本布局、ffmpeg）、
`theme.py`（调色板/字体/截断）、`api.py`、`cli.py`。

## 仓库与数据约定

- 时间统一用 **Git committer timestamp**（epoch 秒）；`author_time` 也保存在 collection 中。
- 默认全部 refs 含分支/远程跟踪分支/标签；merge commits 也计入（和普通提交一样显示一个点）。
- 同一 hash 在多个来源中只算一个；主仓库归属于输入顺序最早的来源，`repos_seen` 保留全部。
- 每个有消息提交只属于一个轨道；`dataset.repos` 的 `points_only=true` 轨道仅画点（支持多个）。
  如果 points-only 提交落在有消息提交的时间范围之外，会为这些外部时间点添加轴上锚点使它们仍可见；
  范围内的 points-only 提交完全不影响配速/缩放。它们不进入日志、标签、轨道高度、speed warp 或 zoom 统计。
- 作者归一：同名或同邮箱（忽略大小写）做并查集合并，显示名取簇内最常见名字，别名保留。
- 极密爆发（大量同秒提交，水平上不可分）有渲染安全阀：默认同屏最多保留最新 20 个带消息点/标签。
  时间线数学上的可见数可更高；此阀只限制绘制，不改变缩放目标。
- `render_video` 的 `[start,end)` 小段通过从0模拟状态实现，输出时长严格等于区间长度；
  这保证渐变/滑入状态与完整片一致。

## 已知边界

- 视频渲染目前固定 1920×1080、60 fps、H.264 High/CRF16/preset slow；可用 `--opt` 调时间线数值，
  但不能只靠命令行改分辨率/帧率/编码器（需改 `render.py` 常量）。
- 默认中文文案按微软雅黑/Bahnschrift/Consolas 调版式；其他字体回退后宽度可能略有不同。
- 私有仓库依赖本机 git 凭据；工具不会保存凭证。远程缓存为 `--filter=blob:none` 的 bare mirror，
  服务器不支持 filter 时自动退回普通 `--mirror`。
- `--range A..B` 直接表达 Git 修订范围；与 `--branch` 二选一。日期范围在 `build --since/--until`。
- 没有音频轨；没有自动合并“实质相同仓库”；同一 hash 多源时归入最早输入源（`repos_seen` 留痕）。

## 许可

[MIT](LICENSE)。
