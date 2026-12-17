# 色卡变装 · swatch-outfit-turn

准备好四套造型，跟你的 AI 说一句「帮我做个色卡变装」，它会一步步带你做出一条约 11 秒的竖版短视频：人原地转身，每转一次换一套衣服；身后飞进三张大色卡，色卡盖住的地方，衣服显出颜色，其余部分是黑白。

<p align="center"><img src="docs/demo.gif" width="320" alt="色卡变装示例：白模转身换四套衣服"></p>

形式参考抖音创作者 **@陶阿狗君** 的作品。用它做出来的视频，发布时请注明「形式参考 @陶阿狗君」。

> ⚠️ **只能用于学习和非商业创作**，商单、广告、带货都不行。许可说明见文末。

## 做出来是什么效果

![从左到右：开场黑白、色卡飞入、显色停住、最后一套](docs/stills.jpg)

<sub>从左到右：开场黑白 → 色卡飞入、衣服跟着显色 → 停住 → 最后一套。示例里的人物是用 Blender 搭的白模，脚本在 demo/。</sub>

- **开场**：人背对镜头，黑白画面，身后是一大片展开的色卡扇面；她转回正面，扇面缩小、沉到画面底部，变成一圈色卡轮
- **换装**：人转到背面，再快转一圈，换上下一套衣服；同时三张大色卡旋转着飞到身后，她转回正面停住。旧色卡会先飞走，新色卡再飞进来
- **显色**：衣服只在被这套色卡挡住的地方显出颜色，其余是黑白，所以颜色会跟着色卡一起「飞」进画面
- **节奏**：四套造型，每套约 2.2 秒，换装点在 2.19 / 4.40 / 6.62 / 8.84 秒，正好落在 108 BPM 音乐的重拍上
- **成片**：1080×1920 竖版，59.94 帧/秒，约 11 秒，直接能发抖音、小红书

## 你需要准备什么

| 准备什么 | 说明 |
|---|---|
| 四套造型 | 同一个人的四套衣服，每套一张全身图或一段文字描述 |
| 每套三个颜色 | 每套飞进来的三张色卡的颜色，比如这套衣服的主色、辅色、点缀色；不会选的话，让 AI 从造型图里帮你取 |
| 一首歌 | 你有权使用的音乐，108 BPM 左右最顺 |
| 一个能生成视频的平台 | 用来出四条「原地转一圈」的视频，会花这个平台的额度 |
| 一台电脑 | 装了支持 skill 的 AI Agent（比如 [Claude Code](https://claude.com/claude-code)、[Codex](https://github.com/openai/codex) 等）、[uv](https://docs.astral.sh/uv/) 和 ffmpeg；Apple 芯片的 Mac 或有 NVIDIA 显卡的电脑，抠图会快很多 |

## 怎么用

这个仓库是一个 **skill**（技能包），给 AI Agent 用的。装进你的 AI Agent 以后，你只要用中文跟它说想做什么，它会照着里面的说明，一步步带你做完，命令都不用自己敲。

**1. 安装**

以 Claude Code 为例；用 Codex 等其他 AI Agent，就放进它们各自的 skills 目录。

```bash
git clone https://github.com/aaronfu0713-lang/swatch-outfit-turn ~/.claude/skills/swatch-outfit-turn
```

**2. 跟你的 AI 说**

打开你的 AI Agent，比如这样说：

> 帮我做个色卡变装。四套造型是：红上衣配黑短裙、黄色帽衫配蓝裤子、绿色连衣裙、粉色外套配卡其裤。

**3. 它会带你走完这几步**

1. 帮你确认每套的三个卡色
2. 给你四条转身视频的提示词，你拿去生成视频；它会先给你过目，不会自己花你的额度
3. 抠图、算每一帧人转到了多少度，出一张检查图，确认四条视频都转对了方向（每条约 2–4 分钟）
4. 先出几张静帧给你看，确认后再出整条（约 10–15 分钟）
5. 把你的音乐配上去，重拍对准换装点

出转身视频最容易出错的地方是方向：要「正面 → 脸朝画面左 → 背面 → 脸朝画面右 → 正面」。提示词模板和要求见 [references/clip-prompt.md](references/clip-prompt.md)。

## 不用 AI，直接敲命令

```bash
cd engine && uv sync
uv run python scripts/prep_clips.py data/clips L1=a.mp4 L2=b.mp4 L3=c.mp4 L4=d.mp4
uv run python scripts/clip_sheet.py data/clips out/clips_sheet.jpg      # 检查转身方向
cp config/example.json config/my.json                                   # 改里面的 colors
uv run python scripts/render.py config/my.json data/clips out/成片_无声.mp4
```

## 它是怎么做的

色卡怎么飞、扇轮怎么转、人什么时候转身、什么时候换装，都是对照原片逐帧量出来的，存在 `engine/data/motion.json` 里。想学怎么量的，看 [references/how-measured.md](references/how-measured.md)，测量脚本在 `engine/measure/`。

上面的示例是这样做出来的：`demo/mannequin.py` 用 Blender 搭白模、渲出四条转身视频，再按正常流程出片，`demo/readme_assets.py` 生成动图和关键帧。

## 许可

- 代码：[PolyForm Noncommercial 1.0.0](LICENSE.md)
- 文档：[CC BY-NC 4.0](LICENSE-docs.txt)
- 动作数据：只供学习，见 [NOTICE.md](NOTICE.md)

三者都只允许非商业使用。抠图用的是开源模型 [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting)（MIT 许可），第一次运行时会自动下载。
