# BananaMR v0.1.1

PICO Space Pro 上的单人混合现实原型。开启「真人跟随」并授权相机后，应用在视野内选择一名候选人，并将约 1.8 米高的 3D 香蕉叠加在其身前。原型保留真实环境透视，不擦除真人像素，也不处理多人。关闭跟随时不再提交推理任务。

「预览模型」只展示香蕉，用于模拟器上验证渲染。它不申请相机权限、不模拟检测成功。

已验证：APK 构建、SpatialML 管线包校验、模拟器启动、[香蕉模型预览](verification/emulator-preview.png)和系统相机授权弹窗。Space Pro 真机的推理和跟随效果尚未验证。

## 在模拟器跑真实推理

模拟器里的「检测图片」和「检测视频」使用 LiteRT 在 CPU 上运行同一份 `detection.tflite`，不调用 SpatialML 系统服务。通过系统文件选择器打开图片或视频；可先将素材放入模拟器的下载目录：

```bash
adb -s emulator-5554 push ./person.mp4 /sdcard/Download/
adb -s emulator-5554 shell am broadcast -a android.intent.action.MEDIA_SCANNER_SCAN_FILE -d file:///sdcard/Download/person.mp4
adb -s emulator-5554 logcat -s BananaMR:I
```

选一段单人从左向右走、最后走出画面的视频。应用最多处理前 30 秒，每隔 200 毫秒取一帧，`cpu_media` 日志会记录原始分数及检出时的归一化坐标。视频不会作为场景背景播放；香蕉在固定深度平面上随真实检测坐标移动，无有效候选时隐藏。这个模式验证模型、坐标和渲染联动；它不验证头显双目深度、实时透视或真人贴合。

在 PICO Emulator 6.3 上，已用 MediaPipe 的 `pose.jpg` 和纯色图片分别验证检出与未检出；另用把测试图横移并在首尾留空的 MP4 验证时序，检出期间的横坐标从 `0.337` 移到 `0.665`，首尾均未检出。横移视频验证的是图像坐标响应，不是步态或真实环境遮挡。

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

1. 确认进入 Mixed Stage 能看到现实环境。「真人跟随」申请相机权限；拒绝时仍能预览模型。
2. 授权后站在 1–3 米内，分别测试原地站立、横穿视野、前后移动。快速转头时观察香蕉是否漂移；检查两眼看到的位置是否对齐。
3. 真人离开视野后香蕉应隐藏，回到视野后应重新出现。关闭再开启跟随，确认没有残留模型。
4. 日志用 `adb -s <头显序列号> logcat -s BananaMR:I`。`person_pipeline_loaded` 表示管线已加载，`person_readback hasTarget=true` 表示结果通过了检测与深度过滤；两条日志均不能代替双眼实际对齐的观察。

## 处理路径

PICO SpatialML 内处理双目图像，使用轻量人体模型找到置信度最高的候选人，对躯干附近的点做双目定位。应用每次只回读一组由置信度和三维位置组成的数值，不保存或传出图像。香蕉通过持续相机锚点随结果更新；快速转头时的对齐和实际延迟仍需在 Space Pro 上测量。原型未实现相机曝光时刻的 Stage 重投影。

人体模型和预处理来自 [PICO PosePipelineApp](https://github.com/Pico-Developer/PICO-Spatial-SDK-Sample-SpatialML/tree/5730a02c9fc07119b32d42dc4d74defa9cbfa0e5/PosePipelineApp)。双目算子接线参考 [PICO Face MediaPipe Spatial Pipeline](https://huggingface.co/picoxr/face-mediapipe-pipeline/tree/6ca583b360a9c3270b6fad8e3901565a2ddb96bb)。相关许可见 `app/src/main/assets/SpatialML/banana/`。
