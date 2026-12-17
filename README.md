# swatch-outfit-turn · 色卡变装

人物原地转身换四套造型，身后飞入三张大色卡：色卡盖住的地方人身上显出原色，其余是黑白；底部一圈色卡扇轮跟着转。输出约 11 秒的竖版视频（1080×1920，59.94 帧/秒）。

形式参考抖音创作者 **@陶阿狗君** 的作品。动作数据是对照原片逐帧量出来的，**只供学习**，详见 [NOTICE.md](NOTICE.md)。

> ⚠️ **仅限非商业使用。** 代码按 [PolyForm Noncommercial 1.0.0](LICENSE.md) 许可，文档按 [CC BY-NC 4.0](LICENSE-docs.txt) 许可。商单、广告、带货请勿使用。

## 作为 Claude skill 使用

把整个目录放进 skills 目录（例如 `~/.claude/skills/swatch-outfit-turn/`），然后对 Claude 说「做个色卡变装」。完整流程见 [SKILL.md](SKILL.md)。

## 直接用命令行

需要 [uv](https://docs.astral.sh/uv/) 和 ffmpeg。

```bash
cd engine && uv sync
# 1. 四条转身素材（要求见 references/clip-prompt.md）
uv run python scripts/prep_clips.py data/clips L1=a.mp4 L2=b.mp4 L3=c.mp4 L4=d.mp4
uv run python scripts/clip_sheet.py data/clips out/clips_sheet.jpg   # 检查方向
# 2. 配卡色：复制 config/example.json 为 config/my.json，改 colors
# 3. 出片（无声）
uv run python scripts/render.py config/my.json data/clips out/成片_无声.mp4
```

换装时间点在 2.19 / 4.40 / 6.62 / 8.84 秒，配 108 BPM 左右的音乐最顺。

## 目录

| 路径 | 内容 |
|---|---|
| SKILL.md | 给 Claude 的使用说明 |
| references/ | 出转身素材的要求与提示词模板；动作数据怎么量的 |
| engine/ | 合成引擎（Python）、测量脚本、动作数据 |

## 第三方

抠图用 [BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet_HR-matting)（MIT），首次运行时自动下载。
