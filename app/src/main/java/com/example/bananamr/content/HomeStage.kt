package com.example.bananamr.content

import android.Manifest
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.os.Build
import android.util.Log
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.pico.spatial.core.ecs.AnchorComponent
import com.pico.spatial.core.ecs.AnchorEntity
import com.pico.spatial.core.ecs.AttachmentPanelComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.anchor.AnchorTarget
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.ui.design.Button
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.content.attachmentPanelComponent
import kotlinx.coroutines.CancellationException

private class DemoRun(val media: DemoMedia)

@Composable
fun HomeStage() {
    val context = LocalContext.current
    val emulator = Build.DEVICE.startsWith("pico_spaceos_emulator") ||
        Build.FINGERPRINT.contains("pico_spaceos_emulator")
    val demoAvailable = emulator && (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
    val readyMessage = when {
        demoAvailable -> "选择测试素材开始检测"
        emulator -> "可预览香蕉模型"
        else -> "跟随为实验功能，尚未排除屏幕人物"
    }
    var preview by remember { mutableStateOf(false) }
    var tracking by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf(readyMessage) }
    var target by remember { mutableStateOf<Vector3?>(null) }
    var mediaTarget by remember { mutableStateOf<DemoTarget?>(null) }
    var demo by remember { mutableStateOf<DemoRun?>(null) }
    fun startDemo(media: DemoMedia) {
        preview = false
        tracking = false
        target = null
        mediaTarget = null
        demo = DemoRun(media)
    }
    LaunchedEffect(demo) {
        val media = demo?.media ?: return@LaunchedEffect
        Log.i("BananaMR", "demo_started sample=${media.name}")
        message = "${media.label} · 正在检测…"
        try {
            detectDemoMedia(context.applicationContext, media) { detection ->
                mediaTarget = detection
                message = "${media.label} · " + when {
                    detection == null -> "未检测到人"
                    detection.fitted -> "已按轮廓调整宽高"
                    else -> "轮廓不足 · 使用默认尺寸"
                }
            }
            if (media.video) {
                mediaTarget = null
                message = "${media.label} · 检测完成"
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.e("BananaMR", "cpu_media_failed", error)
            mediaTarget = null
            message = "${media.label} · 检测失败"
        }
    }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        tracking = it
        if (!it) message = "相机未授权，可继续预览模型"
    }
    LaunchedEffect(tracking) {
        if (tracking) {
            try {
                trackPerson(context.applicationContext, { message = it }, { target = it })
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMR", "SpatialML unavailable", error)
                target = null
                tracking = false
                message = "跟随不可用，请确认使用 Space Pro 真机"
            }
        }
    }

    val banner = attachmentPanelComponent {
        PicoTheme {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(text = if (demoAvailable) "大香蕉 MR · 模拟器测试" else "大香蕉 MR")
                Text(text = if (preview) "空间预览 · 移动视角看侧面" else message)
                if (demoAvailable) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        DemoMedia.entries.forEach { sample ->
                            Button(onClick = { startDemo(sample) }) { Text(text = sample.label) }
                        }
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (!emulator) Button(onClick = {
                        Log.i("BananaMR", "tracking_button pressed active=$tracking")
                        preview = false
                        if (tracking) {
                            tracking = false
                            target = null
                            message = "跟随已关闭"
                        } else if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                            PackageManager.PERMISSION_GRANTED
                        ) {
                            tracking = true
                        } else {
                            permission.launch(Manifest.permission.CAMERA)
                        }
                    }) { Text(text = if (tracking) "关闭跟随" else "实验跟随") }
                    Button(onClick = {
                        preview = !preview
                        tracking = false
                        target = null
                        demo = null
                        mediaTarget = null
                        message = readyMessage
                        Log.i("BananaMR", "preview=$preview")
                    }) { Text(text = if (preview) "关闭预览" else "预览模型") }
                }
            }
        }
    }
    val anchor = remember(emulator) {
        AnchorEntity(AnchorTarget.createCameraTarget()).apply {
            components.get<AnchorComponent>()?.trackingMode =
                if (emulator) AnchorComponent.TrackingMode.ONCE else AnchorComponent.TrackingMode.CONTINUOUS
        }
    }
    var model by remember { mutableStateOf<Entity?>(null) }
    var previewModel by remember { mutableStateOf<Entity?>(null) }
    SpatialView(
        modifier = Modifier.size(1.dp),
        initial = { content, _ ->
            val controls = AnchorEntity(AnchorTarget.createCameraTarget()).apply {
                components.get<AnchorComponent>()?.apply {
                    positionOffset = Vector3(0f, 0.32f, -1.05f)
                    trackingMode = AnchorComponent.TrackingMode.ONCE
                }
                addChild(Entity().apply { components[AttachmentPanelComponent::class.java] = banner })
            }
            content.addEntity(controls)
            content.addEntity(anchor)
            val previewAnchor = AnchorEntity(AnchorTarget.createCameraTarget()).apply {
                components.get<AnchorComponent>()?.apply {
                    positionOffset = Vector3(0.60f, -0.10f, -2.35f)
                    trackingMode = AnchorComponent.TrackingMode.ONCE
                }
            }
            content.addEntity(previewAnchor)
            try {
                model = Entity.loadSuspend("asset://SpatialML/banana/banana.glb").apply {
                    enabled = false
                    anchor.addChild(this)
                }
                previewModel = Entity.loadSuspend("asset://SpatialML/banana/banana.glb").apply {
                    enabled = false
                    previewAnchor.addChild(this)
                }
                Log.i("BananaMR", "banana_model_loaded")
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMR", "banana_model_failed", error)
                message = "香蕉模型加载失败"
            }
        },
        update = { _, _ ->
            if (tracking) {
                target?.let { anchor.components.get<AnchorComponent>()?.positionOffset = it }
            }
            model?.let { entity ->
                mediaTarget?.let { detection ->
                    entity.components.get<TransformComponent>()?.apply {
                        setPosition(detection.position)
                        setScaleVector(detection.scale)
                    }
                }
                entity.enabled = !preview && (if (tracking) target != null else mediaTarget != null)
            }
            previewModel?.enabled = preview
        },
    )
}
