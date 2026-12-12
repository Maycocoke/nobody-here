# BananaMR 开发文档

**代码基线：** v0.2.4 / `59be142` · **项目路径：** `/Users/bytedance/banana`

**应用：** `com.example.bananamr` · `versionCode=11` · ARM64

**开发环境：** Kotlin / SpatialUI / PICO Spatial SDK 6.3.4、Android SDK 35、JDK 21、PICO CLI。

**配套文档：** [产品需求文档](BananaMR-产品需求文档.md)

## 1. 当前架构

```text
真机：双目透视 → 左眼 128×128 → BlazePose 检测 → 去重、最多 3 人
      → 每人 5 点双目测距 → 立体筛选 → 数值回读
      → 临时轨迹匹配 → 每人一根 3D 香蕉

模拟器：内置图像/视频 → LiteRT CPU 检测 → 姿态模型输出分割
        → 估计二维宽高 → 固定深度显示香蕉

独立音频：用户授权麦克风 → 本地声音活动门限 → 播放合成 WAV
```

真机视觉链路运行在 Mixed Full Space，保留系统透视。应用回读的是数值，不能把 Kotlin 层理解成能访问双目原始画面。模拟器的素材路径不依赖 SpatialML 系统服务：当前镜像的服务曾因 QNN 库依赖 `dspqueue_create` 解析失败，在加载模型前就退出。调阈值或延长超时不能修复该启动问题。

## 2. 接口与关键文件

| 组件 | 实现与约定 |
|---|---|
| `app/src/main/assets/SpatialML/banana/pipeline/inference.json` | 双目取流、左眼缩放、检测、去重、测距和立体筛选。检测模型来自 PICO 官方 PosePipelineApp，管线配置执行目标为 NPU；实际头显运行待验。 |
| `PersonTracking.kt` / `PeopleTracker.kt` | 回读通过筛选的候选位置；按位置和速度做帧间匹配，最多 3 个临时 ID。丢失目标当前帧隐藏，短暂保留轨迹以便重匹配。定位仍使用相机相对坐标，未对齐采集时刻的头显位姿。 |
| `HomeStage.kt` | 控制面板、开关授权、诊断、模型池和预览。预览用一次性相机锚点确定空间位置；真机跟随用持续相机锚点；当前没有普通设置窗口。 |
| `MediaInference.kt` / `DemoCandidates.kt` / `DemoSilhouette.kt` | 模拟器调试样例，用 LiteRT 的 CPU 路径跑检测和轮廓分割。二维外框映射到固定深度平面；轮廓不足时用默认尺寸，不输出米制体型。 |
| `BananaVoice.kt` / `res/raw/banana_voice.wav` | `RECORD_AUDIO` 授权后，以 16 kHz 单声道做声音活动判断；播放时及冷却期间不采集，退出生命周期时释放。试听不需要麦克风。当前不做来源识别或语音替换。 |

Kotlin 文件位于 `app/src/main/java/com/example/bananamr/content/`。模型和音效可用 `tools/generate_banana.py` 与 `tools/generate_banana_voice.py` 重建。

### BlazePose 输出与回读协议

- 检测输入为 `[1,128,128,3]` RGB FP32。`box_scores [1,896,1]` 是候选原始分数，`0.85` 是过滤阈值，不是 85% 概率。
- `box_coords [1,896,12]` 包含四个框回归值和四对参考点回归值。结合预设候选位置解码；用框与邻近髋点去重，用双髋中点附近与方向尺度参考点之间的位置作中心。检测器不输出分割、三维位置、实际身高或体宽。
- 每名候选取中心和四个周边点；中心深度有效后，还需要相对两个周边三点平面都表现为一致凸起。缺深度、几何退化或证据不足都拒绝。这是保守的几何启发式，会漏真人，也可能把非平面显示场景放行。
- `tracking_result` 为 14 个浮点数：`3 × [score, x, y, z] + [candidateCount, depthCount]`。未通过的槽位清零。`candidateCount` 是去重后且限制为 3 的候选数；`depthCount` 是中心深度有效数；通过立体筛选的人数由 Kotlin 解码后统计。修改输出协议时需同步管线、解码和单测。

## 3. 构建、部署和验证

```bash
cd /Users/bytedance/banana
./gradlew testDebugUnitTest assembleDebug
node tools/test_geometry_gate.cjs
pico-cli spatialml pipeline verify --package app/src/main/assets/SpatialML/banana
pico-cli device list
PICO_DEVICE='替换为头显序列号'
pico-cli app install app/build/outputs/apk/debug/app-debug.apk --device "$PICO_DEVICE" --replace
pico-cli app launch com.example.bananamr --device "$PICO_DEVICE"
adb -s "$PICO_DEVICE" logcat -v threadtime BananaMRDiag:I BananaMRVoice:I BananaMR:I AndroidRuntime:E '*:S' \
  | tee BananaMR-v0.2.4-headset.log
```

构建需要 JDK 21 和 Android SDK 35；若 Gradle 找不到 SDK，设置 `ANDROID_HOME` 或在本地 `local.properties` 指定 `sdk.dir`。安装真机前开启 USB 调试并授权电脑。若 Mac 找不到 `adb`，可以用 `"$HOME/Library/Android/sdk/platform-tools/adb"`。

| 验证层 | 当前结论与下一次验证 |
|---|---|
| 主机 | APK 构建及签名校验通过。Kotlin 单测覆盖轨迹、回读与声音门限；Node 测试执行实际管线脚本，验证采样、正放/斜放平面拒绝、凸起通过和无效深度。静态校验仅表明包的结构有效。 |
| 模拟器 | 验过固定空间预览、样例真实 CPU 推理、三人同帧及轮廓调宽高、诊断、试听。不能据此判断真机 NPU、实时双目或屏幕过滤。 |
| 真机 | v0.2.4 已验证相机与空间数据授权、管线加载及零目标回读。接下来开启诊断，逐项核对「检出 → 中心深度 → 立体通过 → 显示」。测单人、仅屏幕、真人经屏幕前，再做交叉、出画和转头测试。 |

若没出现 `people_pipeline_loaded`，先查权限、服务与管线初始化。检出长期为零时看取流和推理；有检出但中心深度为零时看双目；中心深度有值但立体通过为零时看五点筛选；立体通过却没显示时查模型加载、启用和坐标。`visible` 仅表示应用启用的模型数；`age_ms` 是距上次应用回读的时间，不是曝光到显示的延迟。保留 OS 版本、场景、距离和日志时间戳。

本地归档 APK：`artifacts/apk/BananaMR-v0.2.4-SpacePro-test.apk`。完整步骤见[真机测试指引](headset-test.md)。从 Git 检出项目时，可按上方命令重新构建 APK。

## 4. 后续实现方案与验证门槛

| 任务 | 实施与判定 |
|---|---|
| **P0：校准现场筛选** | 先在真机验证相机输入与系统窗口的关系，实体屏幕与虚拟窗口分别测试。记录多点有效率、通过数、漏检和误检。若多点方案无法兼顾真人与屏幕，评估可靠的屏幕平面证据或分割后校验，再决定修改哪一环。 |
| **P1：普通窗口** | 用默认普通空间窗口承载设置，按需进入 Stage。让普通窗口和 Stage 共享两项独立状态；验证仅语音开启的容器与权限路径，并确认关闭、退回、切后台时释放传感器。 |
| **P1：位姿和尺寸** | 先验证同帧 RGB、相机标定、曝光时间戳和历史头显位姿能配对，将坐标投到 Stage，再估计人物轮廓、世界坐标宽高和稳定尺度。遮挡或出画时拒绝异常尺寸更新。比较浅内弯与现有香蕉，按正面、侧面和双眼覆盖验收。 |
| **P2：提高多人上限** | 测量 NPU、每人测距和场景更新的耗时及抖动。用实拍多人物样例和真机交叉场景验证重复、跳轨和重现，再提升并发；管线、协议、轨迹与模型池同时调整。 |
| **P2：语音转换** | 将声音活动、节奏映射、声源归属和输出分开验证。用实测确认现场与电视可否区分；开放式头显无法由应用消除直达耳朵的原声，完整替声依赖经验证的隔音及低延迟回放路径。 |

每次功能增量完成后做对应的验证与一次 Git 提交。交付真机测试包时记录版本、提交、签名验证结果和测试边界；不要把模拟器样例或静态验证写成真机验收。
