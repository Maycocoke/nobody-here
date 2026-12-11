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
import com.pico.spatial.core.math.EulerAngles
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.ui.design.Button
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.content.attachmentPanelComponent
import kotlinx.coroutines.CancellationException

private class DemoRun(val media: DemoMedia)
private val PREVIEW_ANGLES = listOf(0f, 60f, 120f, 180f, 240f, 300f)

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
    var previewAngle by remember { mutableStateOf(0) }
    var tracking by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf(readyMessage) }
    var target by remember { mutableStateOf<Vector3?>(null) }
    var mediaTarget by remember { mutableStateOf<Vector3?>(null) }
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
            detectDemoMedia(context.applicationContext, media) { position, _ ->
                mediaTarget = position
                message = "${media.label} · " + if (position != null) "检测到人" else "未检测到人"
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
                Text(text = if (preview) "模型预览 · ${PREVIEW_ANGLES[previewAngle].toInt()}°" else message)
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
                        previewAngle = 0
                        tracking = false
                        target = null
                        demo = null
                        mediaTarget = null
                        message = readyMessage
                        Log.i("BananaMR", "preview=$preview")
                    }) { Text(text = if (preview) "关闭预览" else "预览模型") }
                    if (preview) Button(onClick = {
                        previewAngle = (previewAngle + 1) % PREVIEW_ANGLES.size
                    }) { Text(text = "转个角度") }
                }
            }
        }
    }
    val modelPivot = remember { Entity() }
    val anchor = remember {
        AnchorEntity(AnchorTarget.createCameraTarget()).apply {
            components.get<AnchorComponent>()?.trackingMode = AnchorComponent.TrackingMode.CONTINUOUS
        }
    }
    var model by remember { mutableStateOf<Entity?>(null) }
    val position = if (preview) Vector3(0.60f, -0.10f, -2.35f) else if (tracking) target else mediaTarget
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
            anchor.addChild(modelPivot)
            try {
                model = Entity.loadSuspend("asset://SpatialML/banana/banana.glb").apply {
                    enabled = false
                    modelPivot.addChild(this)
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
            if (position != null) {
                anchor.components.get<AnchorComponent>()?.positionOffset = position
            }
            modelPivot.components[TransformComponent::class.java]
                ?.setEulerAngles(EulerAngles(0f, if (preview) PREVIEW_ANGLES[previewAngle] else 0f, 0f))
            model?.enabled = position != null
        },
    )
}
