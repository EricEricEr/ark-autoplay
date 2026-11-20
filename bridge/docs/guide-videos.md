# 攻略视频数据入口

攻略视频使用独立的 `guide_video` 数据集身份，不改写成 MAA 原始输入日志，也不自动混入按设定采集或日常游玩数据。视频索引、原视频、分析帧、OCR候选、画面复核标注和训练样本分别保留。

## 样本单位与按关卡整理

样本单位为完整对局。一局对应一份样本，同一关卡下保留不同阵容、练度和打法的多局。状态—动作标签是局内步骤，不能把一局里的多个决策点统计成多份完整对局。

当前整局入口为：

```text
python -m bridge.guide_video_episodes --converted <已有批量转换包> --out <新整局数据目录>
python -m ark_core.training.guide_episode_data --dataset <整局数据目录> --processed <统一静态特征目录> --out <新整局训练目录>
```

输出结构为 `stages/<关卡号或关卡号_突袭>/episodes/<对局ID>/`，每局包含 `episode.json`、`trajectory.jsonl`、`actions.jsonl`、`coverage.json` 和保存原转换资料的 `recording/`。原录像、全部分析帧、OCR、编队及可见练度、结算与标注证据均留在同一份对局内。根索引每局一行，NPZ的每个record也对应一局；局内动作数另计。

完整录像与完整动作标注分别记账。仅有稀疏动作标签时，`action_annotations_complete`保持false，未标注时段保留为未知，不补成空动作、等待或连续操作。只有覆盖整局的明确复核记录才能声明动作已完整标注。

整局动作完整性的范围须在复核记录中写明。战术决策与控制事件分别保存：部署、主动开技能、撤退和倍速切换进入已支持的策略动作；选择/查看面板、关闭面板、暂停与恢复保存在 `control_events.jsonl`，不伪造成其他战术类型。自动技能效果不冒充玩家主动操作，游戏内自动作战回放保留其执行来源。

标注文件可包含 `frame_annotations` 与 `frame_annotations_complete`。每条绑定帧ID、时间戳、画面摘要和复核记录，`state`只保存已确认的可见状态，`details`保留阶段、暂停状态与不可确认字段；声明全部帧已检查时必须覆盖本次分析的每一帧。加载或结算画面即使完成检查也可以没有战场数值，不能填写假零值。由动作证据和逐帧复核分别得到的同帧状态有冲突时，转换器报错。

补充参考片与截图可通过 `evidence_files`提供相对路径及摘要，放在来源根下独立的 `evidence/`中。转换时核对并随包保留，不能用参考片替换原片或丢掉时间轴对应关系。完整性表示可见信息的标注范围，未显示的专精、模组等级、潜能、信赖或隐藏游戏状态仍保留未知。

## 已实现的流程

1. 全量读取攻略记录，按视频和分P建立下载身份，保留每一条关卡、队伍和来源关联。
2. 下载明确选中的B站公开分P，保存原件摘要、原始公开元数据和实际返回的画质。当前入口不读取浏览器Cookie，不处理登录、付费内容或其他平台下载；不支持的来源仍保留在索引中。
3. 顺序解码整个原视频，校验解码帧数和时间戳。分析帧使用解码器返回的真实时间戳；分析采样不改变原视频。
4. 使用已有OpenCV和Windows OCR生成画面、文本和文本坐标，不安装软件或语言包。OCR候选默认没有策略监督资格；缺字、多义和未识别字段保持未知。
5. 导出带前后画面、练度证据和复核方式的独立决策。缺少部署位置、朝向、干员身份、动作前可见状态或胜利结算证据的候选保留在包中，单独说明未进入策略监督的原因。
6. 整局入口按关卡归档录像与全时序，再将已复核决策作为局内变长动作序列编码。没有动作标签的整局也保留静态资料和完整观测，不制造监督动作。

同一个合集的不同分P有不同 `video_id`。相同分P关联多个攻略记录时，标注明确选择其中一条，不能用整个合集的标题替代具体关卡证据。索引中的“上场队伍”与实际编队分别保存，未上场但影响天赋的干员不能仅依据索引排除。

## 命令

以下占位符由调用者替换，项目资料及输出使用明确指定的非C盘目录。Python环境需要能导入本仓 `bridge`；训练编码还需要 `core` 及其已有训练依赖。

```text
python -m bridge.guide_video catalog --records <原始记录.jsonl> --out <新索引目录>
python -m bridge.guide_video acquire --catalog <索引目录/catalog.jsonl> --root <视频根目录> --video-id <索引中的video_id>
python -m bridge.guide_video extract --directory <视频根目录/video_id> --sample-fps 2
python -m bridge.guide_video ocr --analysis <视频根目录/video_id/analysis-2fps>
python -m bridge.guide_video propose --analysis <分析目录> --layout <布局.json> --out <新候选目录>
python -m bridge.guide_video_annotations --video <视频根目录/video_id> --annotations <画面复核标注.json> --out <新样本包>
```

历史单步包仍由 `ark_core.training.guide_video_data`兼容读取。当前按整局组织的样本使用上方的 `guide_episode_data`入口。

已有本地视频可用批量入口转换：

```text
python -m bridge.convert_guide_videos --videos <本地视频根> --manifest <转换输入清单.json> --out <新转换目录>
```

输入清单格式为 `guide_video_conversion_inputs/1`，`videos`数组中各项包含 `video_id`、`analysis`、可选的 `annotations` 和 `proposals`。标注文件相对于清单所在目录，分析与候选目录相对于各视频目录。分析版本必须与标注一致。来源根下所有视频都会被枚举，单段失败记账后继续，没有局数或动作数截断。

每段转换后保存 `original.mp4`、原始来源、分析画面、OCR、原始标注、`observations.jsonl` 和 `decisions/`。整段观测流中的 `state_candidates` 为未复核候选，`verified_state` 与掩码只记录实际复核值；没有动作标签的画面不补成“空动作”。`decisions/`沿用既有样本包格式，可由core统一编码。输出 `conversion-report.json`记录每段去向及逐文件摘要，不覆盖原视频或旧转换包。

`acquire` 的 `--video-id` 可重复指定，逐项失败记账后继续；本次有失败时最终退出码非零。`--bvid` 仅适用于索引中只有一个分P的BV，合集使用明确的 `--video-id`。再次请求已完整保存的视频会先校验来源身份和原件摘要，不重复下载。已有分析、标注导出和训练输出不覆盖。

布局文件使用相对于原分析帧的坐标 `[左, 上, 右, 下]`，取值在0至1之间，支持 `costs` 与 `kills_ratio`。各视频的画幅、黑边和HUD位置不同，布局由调用者明确提供。OCR结果记录原文本，候选不修补字母与数字，也不假定画面已经进入战斗。

## 画面复核标注

标注格式为 `guide_video_annotations/1`，包含：

- `video_sha256`、`analysis`、`record_id`、`stage_id`：绑定原件、分析目录及具体来源记录。
- `roster`：实际编队；每名成员保存 `name`、`char_id`、`identity_frames` 和 `review`。`conditions` 的每个可见字段保存 `value` 与 `frames`，未知字段省略。
- `squad_review`：完整编队的独立复核；包含 `complete`、`member_count`、`frames` 与 `review`。只确认上场干员而未确认完整编队的候选不进入策略监督。
- `battle_result`：可见的 `win` 或 `lost`、对应 `frame_id` 和复核记录；未知结果不会得到胜利示范资格。
- `events`：每项保存唯一 `event_id`、`before_frame`、`after_frame`、`action`、`state` 和 `review`。`state` 来自动作前帧，动作发生时间保留为前后帧之间的区间，不伪造成一次精确点击时间。

`review.status` 为 `reviewed` 时还必须有复核者，以及 `assistant_visual_review` 或 `human_visual_review` 的实际方式。自动预测使用其他状态并保留原件，不能只改 `policy_eligible` 布尔值绕过复核检查。

练度字段为 `elite`、`level`、`skill`、`skill_level`、`skill_mastery`、`module_level`、`potential`、`trust`。支持只标注部分字段；支持这些字段不等于所有视频已包含或识别了全部字段。等级、精英化、所用技能、技能等级与专精各自保存，不互相推填。

导出时逐个校验被引用画面的摘要和时间先后。部署必须有完整位置及朝向；技能、撤退必须能对应实际编队成员。转换只保存有证据的参数，不创建虚构的MAA回调。

## 训练边界

用户明确指定的默认信赖保存在干员的 `default_conditions.trust`，含 `source=user_default`、`user_rule_id` 和依据；它不填进画面 `conditions`。编码后的 `roster_condition_observed_mask` 与 `roster_condition_default_mask` 分别保存实测和默认来源，`roster_condition_mask` 为有效值的并集；若画面提供实际信赖，实际值优先。潜能与模组等级不接受此默认入口。`module_equipment` 单独保存携带图标与画面依据，不能用携带标志反推模组等级。下载器保留接口公开提供的单文件 `mp4` 系列格式（包括 `mp4720`），不因格式后缀误降清晰度。

整局NPZ按一局一条变长记录编码，完整观测与稀疏动作标签分别保留。对未标注的动作间隔使用 `history_reset`重置动作历史输入，防止把相邻的已标注点误当连续操作。带有整局复核证据的完整动作序列可以保留真实前序动作。视频、关卡和章节家族身份全部保留；编码入口不执行训练/评测划分，也不产生“未见”成绩。突袭映射到明确的 `#f#` 静态关卡；缺少对应模式或关卡时编码报错，不回退普通模式。

NPZ使用既有v1加载器的 `records`、`featvec`、`vocab`、`state_dim` 和 `grid_channels` 键。动作前状态缺失的字段有独立观测掩码；练度保存在 `roster_conditions` 与 `roster_condition_mask`。**现有策略网络尚不读取这些动态练度张量**，因此数据保留和前后向计算通过不能被描述为已完成练度条件训练。

公开视频的许可状态、来源原始权利字段继续保留；可播放、可下载和原创标记不会被改写成作者已授予训练或再分发许可。
