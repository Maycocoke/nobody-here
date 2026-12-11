# BananaMR v0.1.5

PICO Space Pro 上的单人混合现实原型。开启「实验跟随」并授权相机后，应用在视野内选择一名候选人，并将约 1.8 米高的 3D 香蕉叠加在其身前。原型保留真实环境透视，不擦除真人像素，也不处理多人。关闭跟随时不再提交推理任务。

「预览模型」把香蕉固定在进入空间时确定的位置。移动视点可以看到侧面；只有转头而没有移动时，只会改变朝向，不会绕到香蕉旁边。预览不申请相机权限。香蕉使用有厚度的闭合网格，果皮纹理预先烘入明暗；它不会随现场光线变化。`python3 tools/generate_banana.py` 可重新生成同一模型。

已验证：APK 构建、SpatialML 管线包校验、模拟器启动、[香蕉模型预览](verification/emulator-preview.png)和系统相机授权弹窗。Space Pro 真机的推理和跟随效果尚未验证。

## 在模拟器跑真实推理

在 PICO 模拟器上运行调试 APK，在「大香蕉 MR · 模拟器测试」面板里直接点选「有人图片」「缩小人物」「无人图片」或「横移视频」。点选即开始检测，再点同一项可重播，点另一项会切换素材。样例随调试 APK 附带，不用打开系统文件选择器。媒体测试入口仅在 PICO 模拟器的调试版本中显示。

样例使用 LiteRT 在 CPU 上运行 `detection.tflite`，检出后用 PICO PosePipelineApp 的 `landmark.tflite` 输出分割图。应用按可见人物轮廓的宽和高分别调整香蕉；轮廓不足时显示默认尺寸，无候选时隐藏。香蕉在固定深度的空间平面上运动，素材不会作为背景播放。应用每隔 200 毫秒取一个视频时间点，`adb -s emulator-5554 logcat -s BananaMR:I` 可查看坐标、`fitted` 和模型缩放值 `sx` / `sy`。将同一张样例缩至 63% 后，实测 `sx` 从 2.03 降至 1.33，`sy` 从 0.65 降至 0.42。

这是按二维轮廓外框缩放的实验。它不测实际身高、体宽或厚度，也不保证遮住伸出的手脚。真机实验仍用旧的单点定位与固定尺寸；要实现真人覆盖，需把人体轮廓、测距和采集时刻的头显位姿对齐，并用多视角检查覆盖率。

在 PICO Emulator 6.3 上，已用 [MediaPipe 的 `pose.jpg` 示例图](https://storage.googleapis.com/mediapipe-assets/pose.jpg)和纯色图片分别验证检出与未检出；另用把测试图横移并在首尾留空的 MP4 验证时序，检出期间的横坐标从 `0.337` 移到 `0.665`，首尾均未检出。横移视频验证的是图像坐标响应，不是步态或真实环境遮挡。

## 构建与部署

需要 PICO Spatial SDK 6.3.4、Android SDK 35、JDK 21 和已配置的 PICO CLI。若 Gradle 找不到 Android SDK，设置 `ANDROID_HOME` 或在项目根目录的 `local.properties` 设置 `sdk.dir`。

```bash
./gradlew assembleDebug
pico-cli spatialml pipeline verify --package app/src/main/assets/SpatialML/banana
pico-cli device list
pico-cli app install app/build/outputs/apk/debug/app-debug.apk --device <头显序列号> --replace
pico-cli app launch com.example.bananamr --device <头显序列号>
```

## 真机验收

1. 确认进入 Mixed Stage 能看到现实环境。「实验跟随」申请相机权限；拒绝时仍能预览模型。
2. 授权后站在 1–3 米内，分别测试原地站立、横穿视野、前后移动。快速转头时观察香蕉是否漂移；检查两眼看到的位置是否对齐。
3. 真人离开视野后香蕉应隐藏，回到视野后应重新出现。关闭再开启跟随，确认没有残留模型。
4. 日志用 `adb -s <头显序列号> logcat -s BananaMR:I`。`person_pipeline_loaded` 表示管线已加载，`person_readback hasTarget=true` 表示结果通过了检测与深度过滤；两条日志均不能代替双眼实际对齐的观察。
5. **正式版验收：只覆盖现场真人。** 分别测试电视、手机和投影中的人物（不能出现香蕉），以及真人走过播放影片的屏幕（应只跟随真人）。当前实验管线的人体分数和单点双目深度无法区分真人与屏幕上的人物；相机也可能给屏幕表面测出有效深度。需要增加屏幕或平面证据过滤，无法区分时不显示香蕉，并在真机验证后才能宣称满足此要求。

## 处理路径

PICO SpatialML 内处理双目图像，使用轻量人体模型找到置信度最高的候选人，对躯干附近的点做双目定位。应用每次只回读一组由置信度和三维位置组成的数值，不保存或传出图像。香蕉通过持续相机锚点随结果更新；快速转头时的对齐和实际延迟仍需在 Space Pro 上测量。原型未实现相机曝光时刻的 Stage 重投影。

人体模型和预处理来自 [PICO PosePipelineApp](https://github.com/Pico-Developer/PICO-Spatial-SDK-Sample-SpatialML/tree/5730a02c9fc07119b32d42dc4d74defa9cbfa0e5/PosePipelineApp)。双目算子接线参考 [PICO Face MediaPipe Spatial Pipeline](https://huggingface.co/picoxr/face-mediapipe-pipeline/tree/6ca583b360a9c3270b6fad8e3901565a2ddb96bb)。相关许可见 `app/src/main/assets/SpatialML/banana/`。
