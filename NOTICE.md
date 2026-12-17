# 署名与来源说明

## 灵感与动作来源

色卡变装这种形式和动作节奏，来自抖音创作者 **@陶阿狗君** 的作品。
`engine/data/motion.json` 和 `engine/data/person_keys.json` 是对照他的原片逐帧量出来的动作数据（色卡轨迹、扇轮运动、人物转身角度），**只供学习和研究**：

- 不随本 skill 附带原片、原片音乐或原片画面
- 分享用本 skill 做出来的作品时，请注明「形式参考 @陶阿狗君」
- 不得把这份动作数据用于商业用途

## 第三方组件

| 组件 | 用途 | 许可 | 说明 |
|---|---|---|---|
| BiRefNet（ZhengPeng7/BiRefNet_HR-matting） | 抠人 | MIT | 首次运行时从 Hugging Face 下载；加载时会执行模型仓库自带的代码（trust_remote_code） |
| PyTorch、OpenCV、NumPy、SciPy、Pillow、transformers 等 | 运行依赖 | 各自的开源许可 | 由 uv 按 pyproject.toml 安装 |

字体不随 skill 附带，运行时使用系统自带字体。

## 本 skill 自己的部分

- 程序代码：PolyForm Noncommercial 1.0.0（见 LICENSE.md）
- 文档：CC BY-NC 4.0（见 LICENSE-docs.txt）

两者都只允许非商业使用。商用请勿使用。
