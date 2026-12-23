# 飞越校园 · campus-cinematic

用 Codex 规划校园布局和镜头，从 JSON 生成带配乐的 3D 宣传片和可编辑的 Blender 工程。支持穿过校门、环绕建筑、升空、闭环航线、四季光影和音乐卡点。

![云汀书院与松岚大学的竖屏样片抽帧](assets/preview.jpg)

上排是云汀书院，下排是松岚大学。两者均为虚构校园。快速成片使用 OpenGL，Blender 工程保留模型、相机和配乐。粒子、字幕和调色等后期效果以 MP4 为准。

## 在 Linux 上安装

准备 Git、uv、FFmpeg、FFprobe、Noto CJK 字体及支持 OpenGL 3.3 的 EGL 或 X11 环境。

```bash
S="$HOME/.codex/skills/campus-cinematic"
git clone https://github.com/L606-cpu/campus-cinematic.git "$S"
V="$HOME/.local/share/campus-cinematic/venv"
uv venv --python 3.11 "$V"
uv pip install --python "$V/bin/python" -r "$S/scripts/requirements.txt"
uv pip install --python "$V/bin/python" 'bpy>=4.5,<4.6'
```

仅导出 Blender 工程时需要 bpy。打开新的 Codex 对话后，可以直接说「用 $campus-cinematic 做一条云汀书院的 12 秒四季竖屏短片」。

## 运行示例

在项目目录运行以下命令，每次选用新的输出目录。

```bash
S="$HOME/.codex/skills/campus-cinematic"
"$S/scripts/run" preview "$S/assets/river.json" -o preview --size 360x640
"$S/scripts/run" all "$S/assets/river.json" -o river --size 1080x1920 --ss 2
```

查看 `river/movie.mp4` 和 `river/scene.blend`。替换成 [ridge.json](assets/ridge.json) 可试验不同朝向的校门与湖面倒影。

## 制作自己的学校

按[实景取材指南](references/fieldwork.md)整理地图和照片，再按[配置说明](references/scene.md)编辑场地、地标与航线。真实校区需要校准比例和建筑外观，脚本无法仅凭校名自动精确还原。

参见 [Skill 入口](SKILL.md)和[环境、续渲及参考项目](references/runtime.md)。
