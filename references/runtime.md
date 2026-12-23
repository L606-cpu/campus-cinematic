# 运行与交接

Linux 测试环境使用 Python 3.11、FFmpeg 和 FFprobe、OpenGL 3.3 以上的 EGL 或 X11、Noto CJK 字体。可用 CAMPUS_FONT 指定本机中文字体文件。运行时不联网。已安装的本机入口直接执行 `"$S/scripts/run" --help`。可用 CAMPUS_PYTHON 指向其他 Python 解释器。下面是新机器上缺少隔离环境时的建立方法，已有环境先检查复用。

```bash
V="$HOME/.local/share/campus-cinematic/venv"
uv venv --python 3.11 "$V"
uv pip install --python "$V/bin/python" -r "$S/scripts/requirements.txt"
uv pip install --python "$V/bin/python" 'bpy>=4.5,<4.6'
```

仅 blend 或 all 需要 bpy。可用其他 Python 环境直接执行 `python "$S/scripts/campus.py" --help`。系统需有 libx264 和 AAC 编码器。默认字体目录为 /usr/share/fonts/opentype/noto。若 EGL 不可用，检查 GPU 驱动与图形会话。没有图形上下文也可以单独做 plan，或在 bpy 可用时输出 .blend。

同一命令重跑可追加 `--resume`，复用完整镜头。配置、尺寸、音乐、脚本变更时使用新目录。仅续渲会更新已有生成文件，手工改过的工程先另存。预览和正式成片分开存放。计划、轨迹、分镜、音频、成片和校验结果位于输出目录。不要把进度日志当验收。交付外部项目注意检查配置中的绝对路径及真实照片的使用范围。

## 兼容与来源

- [飞越九里](https://github.com/Zzengy-lab/fly-jiuli) 提供了独立机位与朝向、分天气渲染、分段试片的参考。此技能使用独立实现和自制场景，不附带九里模型、原片、音乐或脚本。
- 可把 [Campus 3D Modeling](https://github.com/suhao1314/campus-3d-modeling) 的 site-example 风格 JSON 直接用作输入。支持 sites/parts 及 camera 每行 [帧号,位置 xyz,目标 xyz,焦距毫米]。帧号从 1 开始，默认按 24 fps、36 mm 传感器、横屏推算，改画幅需复核。镜头有 shots 时优先用 shots。材质切换 reveal 不继承。
- 输出的 qingyun.json 对接 [Qingyun Cine](https://github.com/qingyunAGI/qingyun-cine-skill)。如需重新剪辑，把工作目录切到成片目录，用本机已检查过的 build_trailer.py 读取该文件并传 --no-look 防止重复调色。默认输出 recut.mp4，运行前确认没有同名手工成片。镜头相对路径须与 shots/ 一起保留。主流程已有独立的成片与音画检查，不依赖这些外部项目。
