package com.example.bananamr.content

import android.Manifest
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.os.Build
import android.os.SystemClock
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
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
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
import kotlinx.coroutines.delay

private class DemoRun(val media: DemoMedia)

private const val DIAGNOSTIC_TAG = "BananaMRDiag"
private const val SPATIAL_DATA_PERMISSION = "com.picovr.permission.SPATIAL_DATA"

@Composable
fun HomeStage() {
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val emulator = Build.DEVICE.startsWith("pico_spaceos_emulator") ||
        Build.FINGERPRINT.contains("pico_spaceos_emulator")
    val demoAvailable = emulator && (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0
    val readyMessage = when {
        demoAvailable -> "选择测试素材开始检测"
        emulator -> "可预览香蕉模型"
        else -> "实验跟随 · 立体证据不足时不显示"
    }
    var preview by remember { mutableStateOf(false) }
    var tracking by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf(readyMessage) }
    var liveFrame by remember { mutableStateOf<LiveTrackingFrame?>(null) }
    var mediaTargets by remember { mutableStateOf(emptyList<DemoTarget>()) }
    var sampleFrame by remember { mutableStateOf<Pair<Int, Long>?>(null) }
    var demo by remember { mutableStateOf<DemoRun?>(null) }
    var diagnostics by remember { mutableStateOf(false) }
    var voiceEnabled by remember { mutableStateOf(false) }
    var audition by remember { mutableStateOf(false) }
    var voiceStatus by remember { mutableStateOf("") }
    val microphonePermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        voiceEnabled = granted
        voiceStatus = if (granted) "正在启动麦克风…" else "未授权麦克风，可试听香蕉声"
    }
    LaunchedEffect(voiceEnabled, audition, lifecycle) {
        val playingPreview = audition
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            try {
                if (playingPreview) {
                    voiceStatus = "正在试听香蕉声…"
                    playBananaVoice(context.applicationContext, "preview")
                    voiceStatus = "试听完成"
                } else if (voiceEnabled) {
                    listenForBananaVoice(context.applicationContext) { listening ->
                        voiceStatus = if (listening) "香蕉声 · 正在听现场声音" else "香蕉声 · 正在播放"
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMRVoice", "audio_failed", error)
                voiceStatus = if (playingPreview) "试听失败" else "麦克风不可用，可试听香蕉声"
                if (!playingPreview) voiceEnabled = false
            } finally {
                if (playingPreview) audition = false
            }
        }
    }
    var enabledModels by remember { mutableStateOf(0) }
    var diagnosticLines by remember { mutableStateOf(emptyList<String>()) }
    LaunchedEffect(diagnostics) {
        if (!diagnostics) {
            diagnosticLines = emptyList()
            return@LaunchedEffect
        }
        var lastLogAt = -1000L
        while (true) {
            val now = SystemClock.elapsedRealtime()
            val live = liveFrame.takeIf { tracking }
            val sample = sampleFrame.takeIf { !tracking && !preview && demo != null }
            val mode = when {
                tracking -> "live"
                preview -> "preview"
                demo != null -> "sample"
                else -> "idle"
            }
            val detected = live?.candidates ?: sample?.first
            val depth = live?.validDepth
            val geometry = live?.passedGeometry
            val ids = live?.people?.joinToString(",") { it.id.toString() }?.ifEmpty { "-" } ?: "-"
            val ageMs = (live?.receivedAtMs ?: sample?.second)?.let { now - it }
            diagnosticLines = listOf(
                "检出 ${detected ?: "—"} / 中心深度 ${depth ?: "—"} / 立体通过 ${geometry ?: "—"} / 显示 $enabledModels",
                "轨迹 ID $ids · 上次结果 ${ageMs?.let { "$it ms 前" } ?: "—"}",
            )
            if (now - lastLogAt >= 1000) {
                Log.i(DIAGNOSTIC_TAG, "summary mode=$mode candidates=${detected ?: "na"} " +
                    "valid_depth=${depth ?: "na"} geometry_pass=${geometry ?: "na"} " +
                    "visible=$enabledModels ids=$ids age_ms=${ageMs ?: "na"} " +
                    "status=${if (preview) "预览" else message}")
                lastLogAt = now
            }
            delay(500)
        }
    }
    fun startDemo(media: DemoMedia) {
        preview = false
        tracking = false
        liveFrame = null
        mediaTargets = emptyList()
        sampleFrame = null
        demo = DemoRun(media)
    }
    LaunchedEffect(demo) {
        val media = demo?.media ?: return@LaunchedEffect
        Log.i("BananaMR", "demo_started sample=${media.name}")
        message = "${media.label} · 正在检测…"
        try {
            detectDemoMedia(context.applicationContext, media) { detections ->
                mediaTargets = detections
                sampleFrame = detections.size to SystemClock.elapsedRealtime()
                message = "${media.label} · " + when {
                    detections.isEmpty() -> "未检测到人"
                    detections.size > 1 -> "检测到 ${detections.size} 人"
                    detections.single().fitted -> "已按轮廓调整宽高"
                    else -> "轮廓不足 · 使用默认尺寸"
                }
            }
            if (media.video) {
                mediaTargets = emptyList()
                message = "${media.label} · 检测完成"
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.e("BananaMR", "cpu_media_failed", error)
            mediaTargets = emptyList()
            sampleFrame = null
            message = "${media.label} · 检测失败"
        }
    }
    fun hasPermission(permission: String) =
        ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED

    val trackingPermissions = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        val cameraGranted = hasPermission(Manifest.permission.CAMERA)
        val spatialGranted = hasPermission(SPATIAL_DATA_PERMISSION)
        tracking = cameraGranted && spatialGranted
        Log.i("BananaMR", "tracking_permissions camera=$cameraGranted spatial_data=$spatialGranted")
        if (!cameraGranted) message = "请在应用权限中允许相机后重试"
        else if (!spatialGranted) message = "请在应用权限中允许空间数据后重试"
    }
    LaunchedEffect(tracking) {
        if (tracking) {
            try {
                trackPeople(context.applicationContext, { message = it }, { liveFrame = it })
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMR", "SpatialML unavailable", error)
                liveFrame = null
                tracking = false
                message = if (!hasPermission(SPATIAL_DATA_PERMISSION)) {
                    "空间数据未授权，请授权后重试"
                } else {
                    "SpatialML 跟随失败 · 请查看诊断日志"
                }
            }
        }
    }

    val banner = attachmentPanelComponent {
        PicoTheme {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(text = if (demoAvailable) "大香蕉 MR · 模拟器测试" else "大香蕉 MR · 多人测试")
                Text(text = if (preview) "空间预览 · 移动视角看侧面" else message)
                if (demoAvailable) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        DemoMedia.entries.filter { it != DemoMedia.THREE }.forEach { sample ->
                            Button(onClick = { startDemo(sample) }) { Text(text = sample.label) }
                        }
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (demoAvailable) Button(onClick = { startDemo(DemoMedia.THREE) }) { Text(text = DemoMedia.THREE.label) }
                    if (!emulator) Button(onClick = {
                        Log.i("BananaMR", "tracking_button pressed active=$tracking")
                        preview = false
                        if (tracking) {
                            tracking = false
                            liveFrame = null
                            message = "跟随已关闭"
                        } else {
                            val missing = listOf(Manifest.permission.CAMERA, SPATIAL_DATA_PERMISSION)
                                .filterNot(::hasPermission)
                            if (missing.isEmpty()) tracking = true
                            else trackingPermissions.launch(missing.toTypedArray())
                        }
                    }) { Text(text = if (tracking) "关闭跟随" else "实验跟随（最多 3 人）") }
                    Button(onClick = {
                        preview = !preview
                        tracking = false
                        liveFrame = null
                        demo = null
                        mediaTargets = emptyList()
                        sampleFrame = null
                        message = readyMessage
                        Log.i("BananaMR", "preview=$preview")
                    }) { Text(text = if (preview) "关闭预览" else "预览模型") }
                    Button(onClick = { diagnostics = !diagnostics }) {
                        Text(text = if (diagnostics) "关闭诊断" else "开启诊断")
                    }
                }
                if (diagnostics) diagnosticLines.forEach { Text(text = it) }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = { audition = true }) { Text(text = "试听香蕉声") }
                    if (!emulator) Button(enabled = !audition, onClick = {
                        if (voiceEnabled) {
                            voiceEnabled = false
                            voiceStatus = "香蕉声已关闭"
                        } else if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                            PackageManager.PERMISSION_GRANTED
                        ) {
                            voiceStatus = "正在启动麦克风…"
                            voiceEnabled = true
                        } else {
                            microphonePermission.launch(Manifest.permission.RECORD_AUDIO)
                        }
                    }) { Text(text = if (voiceEnabled) "关闭香蕉声" else "开启香蕉声") }
                }
                if (voiceStatus.isNotEmpty()) Text(text = voiceStatus)
            }
        }
    }
    val anchor = remember(emulator) {
        AnchorEntity(AnchorTarget.createCameraTarget()).apply {
            components.get<AnchorComponent>()?.trackingMode =
                if (emulator) AnchorComponent.TrackingMode.ONCE else AnchorComponent.TrackingMode.CONTINUOUS
        }
    }
    var models by remember { mutableStateOf(emptyList<Entity>()) }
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
                models = List(MAX_PEOPLE) {
                    Entity.loadSuspend("asset://SpatialML/banana/banana.glb").apply {
                        enabled = false
                        anchor.addChild(this)
                    }
                }
                previewModel = Entity.loadSuspend("asset://SpatialML/banana/banana.glb").apply {
                    enabled = false
                    previewAnchor.addChild(this)
                }
                Log.i("BananaMR", "banana_model_loaded slots=${models.size}")
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMR", "banana_model_failed", error)
                message = "香蕉模型加载失败"
            }
        },
        update = { _, _ ->
            var enabledCount = 0
            models.forEachIndexed { slot, entity ->
                val live = if (tracking) liveFrame?.people?.firstOrNull { it.slot == slot } else null
                val sample = if (tracking) null else mediaTargets.getOrNull(slot)
                val position = live?.position ?: sample?.position
                if (position != null && !preview) {
                    entity.components.get<TransformComponent>()?.apply {
                        setPosition(position)
                        setScaleVector(sample?.scale ?: Vector3(1f, 1f, 1f))
                    }
                }
                entity.enabled = !preview && position != null
                if (entity.enabled) enabledCount++
            }
            previewModel?.enabled = preview
            enabledModels = enabledCount + if (preview && previewModel != null) 1 else 0
        },
    )
}
