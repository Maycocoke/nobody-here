# BananaMR v0.2.4

项目资料见[文档索引](docs/README.md)。

PICO Space Pro 上的多人混合现实原型。开启「实验跟随（最多 3 人）」并授权相机后，应用对视野内最多 3 名有有效深度的候选人分别叠加约 1.8 米高的 3D 香蕉。保留现实环境透视；关闭跟随即清空香蕉并停止提交推理任务。见[真机测试指引](docs/headset-test.md)。

「预览模型」把香蕉固定在进入空间时确定的位置。移动视点可以看到侧面；只有转头而没有移动时，只会改变朝向，不会绕到香蕉旁边。预览不申请相机权限。香蕉使用有厚度的闭合网格，果皮纹理预先烘入明暗；它不会随现场光线变化。`python3 tools/generate_banana.py` 可重新生成同一模型。

已验证：APK 构建、SpatialML 管线包校验、模拟器启动和[香蕉模型预览](verification/emulator-preview.png)。Space Pro 真机已验证相机与空间数据授权，以及管线加载和结果回读；尚未确认成功检出并跟随真人。

## 在模拟器跑真实推理

在 PICO 模拟器上运行调试 APK，在「大香蕉 MR · 模拟器测试」面板里直接点选「有人图片」「缩小人物」「无人图片」「横移视频」或「三人样例」。点选即开始检测，再点同一项可重播，点另一项会切换素材。样例随调试 APK 附带，不用打开系统文件选择器。媒体测试入口仅在 PICO 模拟器的调试版本中显示。「三人样例」由三份裁切后的 MediaPipe 示例图拼成，模型在同一帧实测检出 3 人。

样例使用 LiteRT 在 CPU 上运行 `detection.tflite`，检出后用 PICO PosePipelineApp 的 `landmark.tflite` 输出分割图。应用按可见人物轮廓的宽和高分别调整香蕉；轮廓不足时显示默认尺寸，无候选时隐藏。香蕉在固定深度的空间平面上运动，素材不会作为背景播放。应用每隔 200 毫秒取一个视频时间点，`adb -s emulator-5554 logcat -s BananaMR:D` 可查看人数、坐标和模型缩放值。

这是按二维轮廓外框缩放的实验。它不测实际身高、体宽或厚度，也不保证遮住伸出的手脚。真机实验对每人测量一个躯干参考点并使用固定尺寸；要实现真人覆盖，需把人体轮廓、测距和采集时刻的头显位姿对齐，并用多视角检查覆盖率。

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

点「开启诊断」查看测距前检出数、有效深度数、已启用模型数、临时轨迹 ID 和结果更新时间。诊断开启时可通过 ADB 导出 `BananaMRDiag` 摘要。参见[真机测试指引](docs/headset-test.md)中的安装、日志导出、同框、交叉、出入画及屏幕误检步骤。

「试听香蕉声」无需麦克风，模拟器和真机都可使用。真机点「开启香蕉声」并授权麦克风后，近处说话可触发一段合成的「bana～na～na～」。这个模式默认关闭，不保存或上传麦克风音频；播放与短冷却期间暂停采集。它用简单的声音活动门限，不识别具体说话人，不区分现场说话和扬声器声音，也不能消除耳朵直接听到的原声。用 `python3 tools/generate_banana_voice.py` 可重建试听音效。

## 处理路径

PICO SpatialML 内处理双目图像。人体检测候选去重后，最多对 3 人各取 5 个点做同帧双目定位。躯干参考点需相对周边采样面一致凸出才放行；缺点、近似平面或深度不一致则不显示。应用只回读通过筛选的分数、坐标和汇总计数；不回读、保存或传出图像。应用用帧间位置和速度维护临时轨迹 ID。真机仍使用持续相机锚点，未实现相机曝光时刻的 Stage 重投影。立体筛选尚未在真机上校准，不能视为已排除所有屏幕人物。见[功能差距与迭代顺序](docs/product-gap.md)。

人体模型和预处理来自 [PICO PosePipelineApp](https://github.com/Pico-Developer/PICO-Spatial-SDK-Sample-SpatialML/tree/5730a02c9fc07119b32d42dc4d74defa9cbfa0e5/PosePipelineApp)。双目算子接线参考 [PICO Face MediaPipe Spatial Pipeline](https://huggingface.co/picoxr/face-mediapipe-pipeline/tree/6ca583b360a9c3270b6fad8e3901565a2ddb96bb)。相关许可见 `app/src/main/assets/SpatialML/banana/`。
