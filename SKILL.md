---
name: swatch-outfit-turn
description: 色卡变装视频：人物原地转身换四套造型，身后飞入三张大色卡，色卡盖住的地方人身上显出原色、其余是黑白，底部一圈色卡扇轮跟着转。用户说做色卡变装、色卡换装、颜色卡变装、潘通色卡转身换衣、swatch outfit change，或者拿来几套造型想做「转一圈换一套、背后色卡配色」的竖版短视频时使用；只有造型图、还没有转身视频时也用（skill 会告诉你怎么出素材）。仅限非商业用途。
---

# 色卡变装

把四条「人原地转一圈」的素材，合成成一条约 11 秒的竖版色卡变装视频。色卡怎么飞、扇轮怎么转、人什么时候转、什么时候换装，都由 `engine/data/motion.json` 里的动作数据决定。这份数据是对照 @陶阿狗君 的原片逐帧量出来的，只供学习，来源见 `NOTICE.md`。

本 skill 只能用于学习和非商业创作（代码 PolyForm Noncommercial，文档 CC BY-NC）。用户要做商单、广告、带货时，直接告诉他这个 skill 不能商用。

## 先问清楚的三件事

1. **四套造型**：每套一张全身参考图或文字描述。动作数据正好是四次换装，所以要四套，不多不少。
2. **每套三个卡色**：每套三张大色卡，填三个十六进制颜色，比如 `#C20221`。第一个放这套的主色（最大面积那件衣服），另两个放辅色和点缀色。用户没给时，可以从造型图里取色，给用户确认。人身上被某套色卡盖住的地方才显色，所以卡色和衣服颜色越接近，效果越好。
3. **配乐**：用用户自己有权使用的音乐。引擎出的是无声视频，最后再配上。

## 流程

所有命令都在 `engine/` 目录下运行。环境用 uv 管理。

### 1. 装环境

```bash
cd engine && uv sync
```

第一次抠图时会从 Hugging Face 下载 BiRefNet 模型，约 1 GB。有 Apple Silicon 时用 MPS，有 NVIDIA 显卡时用 CUDA，否则用 CPU（很慢）。

### 2. 出四条转身素材

按 `references/clip-prompt.md` 的要求和提示词模板，在用户自己的图生视频平台出四条。这一步会花用户的额度：先把四条提示词给用户过目，等他确认再提交。

方向最容易出错：必须是「正面 → 脸朝画面左 → 背面 → 脸朝画面右 → 正面」。

**用户说用白模、手上没有转身素材，或者想先免费试一遍效果**：用 `demo/mannequin.py` 渲四条白模转身视频代替，不花额度。白模的四套衣服颜色是固定的（红上衣配黑短裙、黄色帽衫配蓝裤子、绿色连衣裙、粉色外套配卡其裤），第 4 步的卡色就用下面这组，先给用户过目：L1 `#FF627C #666665 #F2EDE4`，L2 `#FFFA4A #7499CE #F2EDE4`，L3 `#78E4C4 #2E7D62 #F2EDE4`，L4 `#F7C3D3 #D8C6AF #8B6B55`。需要装 Blender（4.x 及以上）。

```bash
blender -b -P ../demo/mannequin.py -- out/mannequin
for L in L1 L2 L3 L4; do
  ffmpeg -v error -y -framerate 24 -start_number 0 -i out/mannequin/${L}_frames/f_%04d.png \
    -filter_complex "color=white:s=1080x1920:r=24[bg];[bg][0:v]overlay=shortest=1,format=yuv420p" \
    -c:v libx264 -crf 14 out/mannequin/$L.mp4
done
```

出来的 `out/mannequin/L1.mp4`–`L4.mp4` 就是第 3 步要的四条素材。

### 3. 预处理素材

```bash
uv run python scripts/prep_clips.py data/clips L1=素材1.mp4 L2=素材2.mp4 L3=素材3.mp4 L4=素材4.mp4
uv run python scripts/clip_sheet.py data/clips out/clips_sheet.jpg
```

`L1`–`L4` 按换装顺序排，名字必须是这四个，因为渲染时按这些名字找素材。预处理会逐帧抠图、量头顶和脚底的位置、算出每帧对应的角度。每条约 2–4 分钟。

预处理完打开 `clips_sheet.jpg` 看一遍：
- 每行第一格应是正面。
- 标 90° 左右那格，脸朝画面左。
- 标 180° 那格是背面。

哪条方向反了、开头不是正面，或者没转满一圈，就重出那一条。不检查直接往下走，成片里人会倒着转或者跳帧。

### 4. 填配置

把 `config/example.json` 复制成 `config/my.json`，把四套的 `colors` 换成第一步定的卡色。别的字段不用动。

### 5. 先出静帧，再出整条

```bash
uv run python scripts/render.py config/my.json data/clips out/check --frames 60,180,300,460,600
uv run python scripts/render.py config/my.json data/clips out/成片_无声.mp4
```

先看静帧：人的大小、位置，色卡颜色对不对。没问题再出整条（1080×1920，59.94 帧/秒，约 11 秒，渲染约 10–15 分钟）。

手上有参考视频、想左右并排对照动作时，加 `--compare 参考视频.mp4`。

### 6. 配乐

换装（新色卡飞入）的时间点分别在 2.19 秒、4.40 秒、6.62 秒、8.84 秒，间隔约 2.22 秒，正好是 108 BPM 的四拍。选的歌最好是 108 BPM 左右，让重拍落在这几个时间点上。用 `-itsoffset` 前后挪动音乐，把重拍对上：

```bash
ffmpeg -i out/成片_无声.mp4 -itsoffset 0.0 -i 配乐.mp3 -map 0:v -map 1:a -c:v copy -c:a aac -shortest out/成片.mp4
```

### 7. 发布时署名

提醒用户发布时注明「形式参考 @陶阿狗君」。这是这份动作数据能拿来学习的前提。

## 引擎在做什么（改东西前先读）

- **层级**：背景和大色卡 → 人 → 扇轮。开场时扇面在人身后，扇轮顶边落到人脚下以后改为挡在脚前，按几何关系自动切换，不写死帧号。
- **显色**：每一帧算出「每套色卡盖住了哪些像素」。人身上被当前这套色卡盖住的地方显原色，其余转成黑白。
- **转身取帧**：按动作数据里的角度，从素材里找相邻两帧，用光流插出中间角度。转得快时，在快门时间内取多个角度平均，做出运动模糊。
- **坐标**：动作数据存的是画面比例坐标。输出尺寸换了，按宽度等比缩放、上下居中。

想改色卡样式（卡头文字、颗粒感），改 `src/swatchspin/textures.py`。想改动作，改 `data/motion.json`；它是怎么量出来的，见 `references/how-measured.md`。
