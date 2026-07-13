# StereoApfWidener

本文由 Codex 于 2026-07-13 根据当前仓库状态整理。StereoApfWidener 是一个基于 JUCE 8 的立体声全通滤波扩宽效果器工程，当前包含 VST3 与 Standalone 两个 Windows x64 构建目标，已经接通五级嵌套全通滤波处理、单一 `wider` 参数、参数状态保存和自定义旋钮界面。

当前运行链路从 JUCE 的 `createPluginFilter` 创建 `LModelAudioProcessor` 开始；宿主在 `processBlock` 中提供音频缓冲区后，处理器读取 `wider` 参数并交给 `ApfStereoWidener`，后者分别使用左右声道的延迟长度与反射系数执行递归全通处理。编辑器通过 `LMKnob` 和 `AudioProcessorValueTreeState::SliderAttachment` 修改同一个参数。

## 根目录

`StereoApfWidener.jucer` 是 Projucer 工程描述文件，登记 `Source` 下的插件处理器、编辑器、扩宽器和自定义控件源码，并引用 JUCE 的音频、事件、图形与 GUI 模块。当前导出配置面向 Visual Studio 2022，包含 Debug 和 Release 配置。

`Builds/VisualStudio2022` 保存 Projucer 生成的 Visual Studio 解决方案与项目文件，当前解决方案包含 VST3、Standalone、Shared Code 和 VST3 Manifest Helper 目标。这里属于生成构建入口，不承载效果器业务实现。

`JuceLibraryCode` 保存 Projucer 生成的 JUCE 聚合头、模块编译单元和插件定义。当前插件名与版本分别为 `StereoApfWidener` 和 `1.0.0`，VST3 与 Standalone 构建开关已经启用。

`StereoApfWidener.py` 是独立的 PyTorch 参数优化与验证脚本，不进入 C++ 插件运行链路。它包含连续延迟和固定整数延迟的双全通模型、频域响应与群延迟计算、相关性损失、延迟取整候选评估、冲激响应工具以及 C++ 参数输出流程，用于产生和检查插件中使用的延迟长度与反射系数。

`L-Model-Readme-skill.md` 记录本 README 使用的仓库扫描、现状描述和验证规则，不参与插件构建。

## 插件入口与处理链路

`Source/PluginProcessor.h` 与 `Source/PluginProcessor.cpp` 定义 `LModelAudioProcessor`。该类继承 `juce::AudioProcessor`，持有 `AudioProcessorValueTreeState` 和一个 `ApfStereoWidener` 实例，注册范围为 0 到 1、默认值为 1 的 `wider` 浮点参数，并提供总线检查、音频块处理、编辑器创建和状态序列化入口。

`LModelAudioProcessor::processBlock` 当前遍历并清空传入的 MIDI 消息，然后取得左右声道缓冲区，将最新的 `wider` 值写入扩宽器并调用 `ProcessBlock`。`getStateInformation` 与 `setStateInformation` 使用 `LMEQ_Settings` XML 节点保存和恢复参数树；程序列表保持单程序占位，`prepareToPlay` 与 `releaseResources` 当前没有额外初始化或清理逻辑。

## 全通扩宽模块

`Source/StereoWidener.h` 定义头文件内实现的 `ApfStereoWidener`。该类为左右声道各保存五级、每级 256 个采样的固定延迟缓冲区，以及两组延迟长度 `m1`、`m2` 和反射系数 `k1`、`k2`；共享环形位置 `pos` 在每个采样后推进。

`ApfStereoWidener::ProcessChain` 使用编译期递归从第五级向前处理单个采样，按当前 `wider` 缩放各级反射系数，并将递归结果写入对应延迟位置。`ProcessBlock` 分别处理左右输入，`Reset` 清空两组延迟状态，`SetWider` 更新下一音频块使用的扩宽强度。

## 编辑器与控件

`Source/PluginEditor.h` 与 `Source/PluginEditor.cpp` 定义 `LModelAudioProcessorEditor`。编辑器当前创建一个标记为 `wider` 的 `LMKnob`，将其连接到处理器参数树，提供可调整大小的窗口，并以 30 Hz 定时重绘；界面布局目前把旋钮放在左上方固定的 64×64 区域。

`Source/LM_slider.h` 与 `Source/LM_slider.cpp` 保存 L-Model 风格的 JUCE 控件。`L_MODEL_STYLE` 继承 `juce::LookAndFeel_V4`，实现旋钮、切换按钮、组合框和弹出菜单的绘制，其中线性滑块与文本按钮绘制入口当前为空实现。

`Custom1_Slider` 在鼠标按下时隐藏指针、松开时恢复并回到原位置。`LMKnob` 组合滑块、标签、自定义外观和参数附件，是当前编辑器实际接入的控件；`LMButton` 与 `LMCombox` 分别封装切换按钮和组合框回调，已经具备实现但尚未加入当前插件编辑器。

## 第三方依赖

插件代码依赖 JUCE 8 的 `juce_audio_basics`、`juce_audio_devices`、`juce_audio_formats`、`juce_audio_plugin_client`、`juce_audio_processors`、`juce_audio_utils`、`juce_core`、`juce_data_structures`、`juce_events`、`juce_graphics`、`juce_gui_basics` 和 `juce_gui_extra` 模块；工程文件当前通过 `C:/JUCE/modules` 查找这些模块。离线优化脚本依赖 Python、PyTorch 及其张量与神经网络接口。

## 当前进度

当前已经完成 JUCE 插件与独立程序构建入口、左右声道五级嵌套全通处理、固定参数表、可调 `wider` 参数、参数与旋钮绑定、XML 状态持久化，以及用于搜索和导出滤波参数的 PyTorch 脚本。

当前仍保留的占位或未接入部分包括空的播放准备与资源释放入口、单程序接口、未用于音频算法的 MIDI 遍历、线性滑块与文本按钮绘制，以及尚未加入编辑器的 `LMButton` 和 `LMCombox`。仓库当前未包含独立的自动化测试目录或测试目标。
