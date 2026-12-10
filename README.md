# BananaMR v0.1

PICO Space Pro 上的单人混合现实原型。开启「真人跟随」并授权相机后，应用在视野内选择一名候选人，并将约 1.8 米高的 3D 香蕉叠加在其身前。原型保留真实环境透视，不擦除真人像素，也不处理多人。关闭跟随时不再提交推理任务。

「预览模型」只展示香蕉，用于模拟器上验证渲染。它不申请相机权限、不模拟检测成功。

已验证：APK 构建、SpatialML 管线包校验、模拟器启动、[香蕉模型预览](verification/emulator-preview.png)和系统相机授权弹窗。Space Pro 真机的推理和跟随效果尚未验证。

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
