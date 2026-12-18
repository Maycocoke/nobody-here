# NobodyHere 文档索引

- [产品需求文档](NobodyHere-产品需求文档.md)
- [开发文档](NobodyHere-开发文档.md)
- [当前真机测试指引](headset-test.md)
- [功能差距与迭代顺序](product-gap.md)
- [历版真机测试指引](archive/)

本机归档在项目的 `artifacts/` 下：

- `artifacts/apk/`：v0.2.0–v0.2.4 真机测试 APK。
- `artifacts/screenshots/`：演示截图。随源码跟踪的验证截图仍在项目的 `verification/` 下。
- `artifacts/audio/`：香蕉声试听 WAV。应用打包使用的音频仍在 `app/src/main/res/raw/` 下。

本机归档文件：`artifacts/apk/BananaMR-v0.2.4-SpacePro-test.apk`、`artifacts/audio/BananaMR-bana-na-na.wav`。从 Git 检出后，可按开发文档重新构建 APK。

`artifacts/` 不随 Git 提交。应用源码、许可文件和打包所需资源保持原位。
