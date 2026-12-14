package com.example.bananamr.content

import android.Manifest
import android.content.Context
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
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import com.pico.spatial.core.ecs.AnchorComponent
import com.pico.spatial.core.ecs.AnchorEntity
import com.pico.spatial.core.ecs.AttachmentPanelComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.SkeletonPoseComponent
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.anchor.AnchorTarget
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.tracking.DataProvider
import com.pico.spatial.tracking.hmd.HMDTrackingData
import com.pico.spatial.tracking.hmd.HMDTrackingProvider
import com.pico.spatial.ui.design.Button
import com.pico.spatial.ui.design.ButtonDefaults
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.content.attachmentPanelComponent
import com.pico.spatial.ui.platform.containers.LocalSpatialNavigator
import com.pico.spatial.ui.platform.containers.SpatialNavigator
import com.pico.spatial.ui.platform.containers.StageStyle
import java.util.Locale
import kotlin.math.abs
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

internal const val BANANA_STAGE_ID = "BananaStage"
internal const val BANANA_STAGE_PANEL_ID = "BananaStagePanel"
internal const val BANANA_MAIN_WINDOW_ID = "BananaControlWindow"
private const val STAGE_PANEL_TAG = "stage"

private const val DIAGNOSTIC_TAG = "BananaMRDiag"
private const val SPATIAL_DATA_PERMISSION = "com.picovr.permission.SPATIAL_DATA"

internal class DemoRun(val media: DemoMedia)

internal object BananaAppState {
    var preview by mutableStateOf(false)
    var tracking by mutableStateOf(false)
    var liveFrame by mutableStateOf<LiveTrackingFrame?>(null)
    var mediaTargets by mutableStateOf(emptyList<DemoTarget>())
    var sampleFrame by mutableStateOf<Pair<Int, Long>?>(null)
    var demo by mutableStateOf<DemoRun?>(null)
    var enabledModels by mutableStateOf(0)
    var stageMessage by mutableStateOf<String?>(null)
    var message by mutableStateOf("")
    var stageOpen by mutableStateOf(false)
    var diagnostics by mutableStateOf(false)
    var diagnosticLines by mutableStateOf(emptyList<String>())
    var voiceEnabled by mutableStateOf(false)
    var audition by mutableStateOf(false)
    var voiceStatus by mutableStateOf("")
    var selectedModel by mutableStateOf(ReplacementModel.RABBIT)
    val poseHistory = StagePoseHistory()
}

private fun isEmulatorDevice(): Boolean =
    Build.DEVICE.startsWith("pico_spaceos_emulator") ||
        Build.FINGERPRINT.contains("pico_spaceos_emulator")

private fun isDemoAvailable(context: Context): Boolean =
    isEmulatorDevice() && (context.applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0

private fun defaultReadyMessage(context: Context): String = when {
    isDemoAvailable(context) -> "选择测试素材开始检测"
    isEmulatorDevice() -> "可预览香蕉模型"
    else -> "点击下方按钮开启真人替换（最多 $MAX_PEOPLE 人）"
}

private fun exitFullSpace(
    navigator: SpatialNavigator,
    scope: CoroutineScope,
    statusMessage: String? = null,
) {
    BananaAppState.tracking = false
    BananaAppState.preview = false
    BananaAppState.demo = null
    BananaAppState.liveFrame = null
    BananaAppState.mediaTargets = emptyList()
    BananaAppState.sampleFrame = null
    if (statusMessage != null) BananaAppState.message = statusMessage
    scope.launch {
        try {
            navigator.openWindowContainer(BANANA_MAIN_WINDOW_ID)
            navigator.closeWindowContainer(BANANA_STAGE_PANEL_ID, tag = STAGE_PANEL_TAG)
            if (BananaAppState.stageOpen) {
                BananaAppState.stageOpen = false
                navigator.closeStage()
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.w("BananaMR", "close_stage_failed", error)
        }
    }
}

@Composable
fun ControlPanelWindow(inStage: Boolean = false) {
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val spatialNavigator = LocalSpatialNavigator.current
    val coroutineScope = rememberCoroutineScope()
    val emulator = isEmulatorDevice()
    val demoAvailable = isDemoAvailable(context)
    val readyMessage = remember(context) { defaultReadyMessage(context) }

    LaunchedEffect(readyMessage) {
        if (BananaAppState.message.isEmpty()) {
            BananaAppState.message = readyMessage
        }
    }

    val stageNeeded = BananaAppState.tracking || BananaAppState.preview || BananaAppState.demo != null
    LaunchedEffect(inStage, stageNeeded) {
        try {
            if (!inStage && stageNeeded && !BananaAppState.stageOpen) {
                BananaAppState.stageOpen = true
                spatialNavigator.openStage(BANANA_STAGE_ID, style = StageStyle.Mixed)
            } else if (inStage && !stageNeeded && BananaAppState.stageOpen) {
                spatialNavigator.openWindowContainer(BANANA_MAIN_WINDOW_ID)
                spatialNavigator.closeWindowContainer(BANANA_STAGE_PANEL_ID, tag = STAGE_PANEL_TAG)
                BananaAppState.stageOpen = false
                spatialNavigator.closeStage()
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            BananaAppState.stageOpen = false
            Log.w("BananaMR", "stage_transition_failed inStage=$inStage needed=$stageNeeded", error)
        }
    }

    val microphonePermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        BananaAppState.voiceEnabled = granted
        BananaAppState.voiceStatus = if (granted) "正在启动麦克风…" else "未授权麦克风，可试听香蕉声"
    }

    val ownsAudio = inStage == BananaAppState.stageOpen
    LaunchedEffect(ownsAudio, BananaAppState.voiceEnabled, BananaAppState.audition, lifecycle) {
        if (!ownsAudio) return@LaunchedEffect
        val playingPreview = BananaAppState.audition
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            try {
                if (playingPreview) {
                    BananaAppState.voiceStatus = "正在试听香蕉声…"
                    playBananaVoice(context.applicationContext, "preview")
                    BananaAppState.voiceStatus = "试听完成"
                } else if (BananaAppState.voiceEnabled) {
                    listenForBananaVoice(context.applicationContext) { listening ->
                        BananaAppState.voiceStatus =
                            if (listening) "香蕉声 · 正在听现场声音" else "香蕉声 · 正在播放"
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMRVoice", "audio_failed", error)
                BananaAppState.voiceStatus = if (playingPreview) "试听失败" else "麦克风不可用，可试听香蕉声"
                if (!playingPreview) BananaAppState.voiceEnabled = false
            } finally {
                if (playingPreview) BananaAppState.audition = false
            }
        }
    }

    fun startDemo(media: DemoMedia) {
        BananaAppState.preview = false
        BananaAppState.tracking = false
        BananaAppState.liveFrame = null
        BananaAppState.mediaTargets = emptyList()
        BananaAppState.sampleFrame = null
        BananaAppState.demo = DemoRun(media)
    }

    fun hasPermission(permission: String) =
        ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED

    val trackingPermissions = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        val cameraGranted = hasPermission(Manifest.permission.CAMERA)
        val spatialGranted = hasPermission(SPATIAL_DATA_PERMISSION)
        BananaAppState.tracking = cameraGranted && spatialGranted
        Log.i("BananaMR", "tracking_permissions camera=$cameraGranted spatial_data=$spatialGranted")
        if (!cameraGranted) BananaAppState.message = "请在应用权限中允许相机后重试"
        else if (!spatialGranted) BananaAppState.message = "请在应用权限中允许空间数据后重试"
    }

    val activeColors = ButtonDefaults.buttonColors(
        containerColor = Color(0xFFD99B00),
        contentColor = Color(0xFF1A1400),
    )
    val defaultColors = ButtonDefaults.buttonColors()
    val buttonSize = ButtonDefaults.buttonSize(width = 336.dp, height = 68.dp)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(32.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp),
    ) {
        Text(
            text = if (demoAvailable) "大香蕉 MR · 模拟器测试" else "大香蕉 MR · 多人替换",
            fontSize = 26.sp,
            fontWeight = FontWeight.Bold,
        )
        Text(
            text = BananaAppState.stageMessage
                ?: if (BananaAppState.preview) "空间预览 · 移动视角看侧面" else BananaAppState.message,
            fontSize = 18.sp,
        )

        if (demoAvailable) {
            Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                DemoMedia.entries.take(3).forEach { sample ->
                    Button(
                        onClick = { startDemo(sample) },
                        size = ButtonDefaults.buttonSize(width = 218.dp, height = 60.dp),
                    ) { Text(text = sample.label, fontSize = 17.sp) }
                }
            }
            Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                DemoMedia.entries.drop(3).forEach { sample ->
                    Button(
                        onClick = { startDemo(sample) },
                        size = ButtonDefaults.buttonSize(width = 218.dp, height = 60.dp),
                    ) { Text(text = sample.label, fontSize = 17.sp) }
                }
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
            if (!emulator) {
                Button(
                    onClick = {
                        Log.i("BananaMR", "tracking_button pressed active=${BananaAppState.tracking}")
                        BananaAppState.preview = false
                        BananaAppState.demo = null
                        if (BananaAppState.tracking) {
                            BananaAppState.tracking = false
                            BananaAppState.liveFrame = null
                            BananaAppState.message = "真人替换已关闭"
                        } else {
                            val missing = listOf(Manifest.permission.CAMERA, SPATIAL_DATA_PERMISSION)
                                .filterNot(::hasPermission)
                            if (missing.isEmpty()) BananaAppState.tracking = true
                            else trackingPermissions.launch(missing.toTypedArray())
                        }
                    },
                    size = buttonSize,
                    colors = if (BananaAppState.tracking) activeColors else defaultColors,
                ) {
                    Text(
                        text = if (BananaAppState.tracking) "关闭真人替换" else "开启真人替换（最多 $MAX_PEOPLE 人）",
                        fontSize = 18.sp,
                    )
                }
            }
            Button(
                onClick = {
                    val next = !BananaAppState.preview
                    BananaAppState.preview = next
                    BananaAppState.tracking = false
                    BananaAppState.liveFrame = null
                    BananaAppState.demo = null
                    BananaAppState.mediaTargets = emptyList()
                    BananaAppState.sampleFrame = null
                    BananaAppState.message = readyMessage
                    Log.i("BananaMR", "preview=$next model=${BananaAppState.selectedModel.name}")
                },
                size = buttonSize,
                colors = if (BananaAppState.preview) activeColors else defaultColors,
            ) {
                Text(
                    text = if (BananaAppState.preview) "关闭模型预览" else "预览${BananaAppState.selectedModel.label}",
                    fontSize = 18.sp,
                )
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
            if (!emulator) {
                Button(
                    enabled = !BananaAppState.audition,
                    onClick = {
                        if (BananaAppState.voiceEnabled) {
                            BananaAppState.voiceEnabled = false
                            BananaAppState.voiceStatus = "香蕉声已关闭"
                        } else if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                            PackageManager.PERMISSION_GRANTED
                        ) {
                            BananaAppState.voiceStatus = "正在启动麦克风…"
                            BananaAppState.voiceEnabled = true
                        } else {
                            microphonePermission.launch(Manifest.permission.RECORD_AUDIO)
                        }
                    },
                    size = buttonSize,
                    colors = if (BananaAppState.voiceEnabled) activeColors else defaultColors,
                ) {
                    Text(text = if (BananaAppState.voiceEnabled) "关闭香蕉声" else "开启香蕉声", fontSize = 18.sp)
                }
            }
            Button(
                onClick = { BananaAppState.audition = true },
                size = buttonSize,
            ) {
                Text(text = "试听香蕉声", fontSize = 18.sp)
            }
        }

        Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
            Button(
                onClick = {
                    val models = ReplacementModel.entries
                    val next = models[(BananaAppState.selectedModel.ordinal + 1) % models.size]
                    BananaAppState.selectedModel = next
                    Log.i("BananaMR", "model_switched model=${next.name}")
                },
                size = buttonSize,
            ) {
                Text(text = "切换物体：${BananaAppState.selectedModel.label}", fontSize = 18.sp)
            }
            Button(
                onClick = { BananaAppState.diagnostics = !BananaAppState.diagnostics },
                size = buttonSize,
                colors = if (BananaAppState.diagnostics) activeColors else defaultColors,
            ) {
                Text(text = if (BananaAppState.diagnostics) "关闭诊断信息" else "开启诊断信息", fontSize = 18.sp)
            }
        }

        if (inStage) {
            Row(horizontalArrangement = Arrangement.spacedBy(24.dp)) {
                Button(
                    onClick = { exitFullSpace(spatialNavigator, coroutineScope, readyMessage) },
                    size = buttonSize,
                ) {
                    Text(text = "退出全空间", fontSize = 18.sp)
                }
            }
        }

        if (BananaAppState.voiceStatus.isNotEmpty()) {
            Text(text = BananaAppState.voiceStatus, fontSize = 16.sp)
        }
        if (BananaAppState.diagnostics) {
            BananaAppState.diagnosticLines.forEach { line ->
                Text(text = line, fontSize = 16.sp)
            }
        }
    }
}

@Composable
fun BananaSpatialStage() {
    val context = LocalContext.current
    val spatialNavigator = LocalSpatialNavigator.current
    val coroutineScope = rememberCoroutineScope()
    val emulator = isEmulatorDevice()
    val readyMessage = remember(context) { defaultReadyMessage(context) }

    LaunchedEffect(Unit) {
        try {
            spatialNavigator.openWindowContainer(BANANA_STAGE_PANEL_ID, tag = STAGE_PANEL_TAG)
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.w("BananaMR", "open_stage_panel_failed", error)
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            BananaAppState.stageOpen = false
            BananaAppState.tracking = false
            BananaAppState.preview = false
            BananaAppState.demo = null
            BananaAppState.liveFrame = null
            try {
                spatialNavigator.closeWindowContainer(BANANA_STAGE_PANEL_ID, tag = STAGE_PANEL_TAG)
            } catch (_: Exception) {
            }
        }
    }

    LaunchedEffect(BananaAppState.tracking) {
        if (BananaAppState.tracking) {
            try {
                trackPeople(
                    context.applicationContext,
                    BananaAppState.poseHistory,
                    { BananaAppState.selectedModel },
                    { BananaAppState.message = it },
                    { BananaAppState.liveFrame = it },
                )
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMR", "SpatialML unavailable", error)
                BananaAppState.liveFrame = null
                BananaAppState.tracking = false
                BananaAppState.message = if (ContextCompat.checkSelfPermission(context, SPATIAL_DATA_PERMISSION) !=
                    PackageManager.PERMISSION_GRANTED
                ) {
                    "空间数据未授权，请授权后重试"
                } else {
                    "SpatialML 跟随失败 · 请查看诊断日志"
                }
            }
        }
    }

    LaunchedEffect(BananaAppState.demo) {
        val media = BananaAppState.demo?.media ?: return@LaunchedEffect
        Log.i("BananaMR", "demo_started sample=${media.name}")
        BananaAppState.message = "${media.label} · 正在检测…"
        try {
            detectDemoMedia(context.applicationContext, media) { detections ->
                BananaAppState.mediaTargets = detections
                BananaAppState.sampleFrame = detections.size to SystemClock.elapsedRealtime()
                BananaAppState.message = "${media.label} · " + when {
                    detections.isEmpty() -> "未检测到人"
                    detections.size > 1 -> "检测到 ${detections.size} 人"
                    detections.single().fitted -> "已按轮廓调整宽高"
                    else -> "轮廓不足 · 使用默认尺寸"
                }
            }
            if (media.video) {
                BananaAppState.mediaTargets = emptyList()
                BananaAppState.message = "${media.label} · 检测完成"
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.e("BananaMR", "cpu_media_failed", error)
            BananaAppState.mediaTargets = emptyList()
            BananaAppState.sampleFrame = null
            BananaAppState.message = "${media.label} · 检测失败"
        }
    }

    LaunchedEffect(BananaAppState.diagnostics) {
        if (!BananaAppState.diagnostics) {
            BananaAppState.diagnosticLines = emptyList()
            return@LaunchedEffect
        }
        var lastLogAt = -1000L
        while (true) {
            val now = SystemClock.elapsedRealtime()
            val live = BananaAppState.liveFrame.takeIf { BananaAppState.tracking }
            val sample = BananaAppState.sampleFrame.takeIf {
                !BananaAppState.tracking && !BananaAppState.preview && BananaAppState.demo != null
            }
            val mode = when {
                BananaAppState.tracking -> "live"
                BananaAppState.preview -> "preview"
                BananaAppState.demo != null -> "sample"
                else -> "idle"
            }
            val detected = live?.candidates ?: sample?.first
            val depth = live?.validDepth
            val ids = live?.people?.joinToString(",") { it.id.toString() }?.ifEmpty { "-" } ?: "-"
            val nearest = live?.people?.minByOrNull { abs(it.position.z) }
            val nearestInfo = nearest?.let {
                String.format(Locale.US, "%.2fm (%.2fx%.2f)", -it.position.z, it.scale.x, it.scale.y)
            } ?: "—"
            val poseInfo = nearest?.pose?.let {
                String.format(
                    Locale.US,
                    "yaw=%.0f roll=%.0f L=%.0f R=%.0f",
                    Math.toDegrees(it.facingYawOffset.toDouble()),
                    Math.toDegrees(it.torsoRoll.toDouble()),
                    Math.toDegrees(it.leftArmAngle.toDouble()),
                    Math.toDegrees(it.rightArmAngle.toDouble()),
                )
            } ?: "na"
            val poseUi = nearest?.pose?.let {
                String.format(
                    Locale.US,
                    "姿态 朝向 %.0f° · 左臂 %.0f° · 右臂 %.0f°",
                    Math.toDegrees(it.facingYawOffset.toDouble()),
                    Math.toDegrees(it.leftArmAngle.toDouble()),
                    Math.toDegrees(it.rightArmAngle.toDouble()),
                )
            } ?: "姿态 —"
            val inferMs = live?.inferMs
            val ageMs = (live?.receivedAtMs ?: sample?.second)?.let { now - it }
            val visible = BananaAppState.enabledModels
            BananaAppState.diagnosticLines = listOf(
                "检出 ${detected ?: "—"} / 有效深度 ${depth ?: "—"} / 显示 $visible / 推理 ${inferMs ?: "—"} ms",
                "最近 $nearestInfo · $poseUi · ${ageMs?.let { "$it ms" } ?: "—"}",
            )
            if (now - lastLogAt >= 1000) {
                Log.i(DIAGNOSTIC_TAG, "summary mode=$mode candidates=${detected ?: "na"} " +
                    "valid_depth=${depth ?: "na"} visible=$visible ids=$ids infer_ms=${inferMs ?: "na"} " +
                    "nearest=$nearestInfo pose=$poseInfo age_ms=${ageMs ?: "na"} status=${if (BananaAppState.preview) "预览" else BananaAppState.message}")
                lastLogAt = now
            }
            delay(500)
        }
    }

    if (!emulator) {
        val hmdProvider = remember { HMDTrackingProvider() }
        DisposableEffect(hmdProvider) {
            val listener = DataProvider.DataListener<HMDTrackingData> { data ->
                val pose = data.hmdPose
                BananaAppState.poseHistory.record(System.nanoTime(), pose.position, pose.rotation)
            }
            hmdProvider.addListener(listener)
            val startResult = hmdProvider.start()
            Log.i("BananaMR", "hmd_tracking_started result=$startResult")
            onDispose {
                hmdProvider.removeListener(listener)
                hmdProvider.stop()
                BananaAppState.poseHistory.clear()
            }
        }
    }

    val quickBar = attachmentPanelComponent {
        PicoTheme {
            Row(
                modifier = Modifier.padding(18.dp),
                horizontalArrangement = Arrangement.spacedBy(20.dp),
            ) {
                Button(
                    onClick = {
                        spatialNavigator.openWindowContainer(BANANA_STAGE_PANEL_ID, tag = STAGE_PANEL_TAG)
                    },
                    size = ButtonDefaults.buttonSize(width = 220.dp, height = 60.dp),
                ) {
                    Text(text = "打开控制面板", fontSize = 18.sp)
                }
                Button(
                    onClick = { exitFullSpace(spatialNavigator, coroutineScope, readyMessage) },
                    size = ButtonDefaults.buttonSize(width = 220.dp, height = 60.dp),
                ) {
                    Text(text = "退出全空间", fontSize = 18.sp)
                }
            }
        }
    }

    val worldRoot = remember { Entity() }
    val demoAnchor = remember {
        AnchorEntity(AnchorTarget.createCameraTarget()).apply {
            components.get<AnchorComponent>()?.trackingMode = AnchorComponent.TrackingMode.ONCE
        }
    }
    val liveParent = if (emulator) demoAnchor else worldRoot
    var modelPools by remember { mutableStateOf<Map<ReplacementModel, List<ModelSlot>>>(emptyMap()) }
    var previewModels by remember { mutableStateOf<Map<ReplacementModel, ModelSlot>>(emptyMap()) }
    SpatialView(
        modifier = Modifier.size(1.dp),
        initial = { content, _ ->
            val quickBarAnchor = AnchorEntity(AnchorTarget.createCameraTarget()).apply {
                components.get<AnchorComponent>()?.apply {
                    positionOffset = Vector3(0f, -0.34f, -1.15f)
                    trackingMode = AnchorComponent.TrackingMode.ONCE
                }
                addChild(Entity().apply { components[AttachmentPanelComponent::class.java] = quickBar })
            }
            content.addEntity(quickBarAnchor)
            content.addEntity(worldRoot)
            content.addEntity(demoAnchor)
            val previewAnchor = AnchorEntity(AnchorTarget.createCameraTarget()).apply {
                components.get<AnchorComponent>()?.apply {
                    positionOffset = Vector3(0.45f, -0.10f, -2.20f)
                    trackingMode = AnchorComponent.TrackingMode.ONCE
                }
            }
            content.addEntity(previewAnchor)
            try {
                val pools = ReplacementModel.entries.associateWith { kind ->
                    List(MAX_PEOPLE) { loadModelSlot(kind, liveParent) }
                }
                val previews = ReplacementModel.entries.associateWith { kind ->
                    loadModelSlot(kind, previewAnchor)
                }
                modelPools = pools
                previewModels = previews
                BananaAppState.stageMessage = null
                Log.i("BananaMR", "models_loaded types=${pools.keys.joinToString(",")} slots=$MAX_PEOPLE")
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMR", "banana_model_failed", error)
                BananaAppState.stageMessage = "3D 模型加载失败"
            }
        },
        update = { _, _ ->
            var enabledCount = 0
            val activeKind = BananaAppState.selectedModel
            val tracking = BananaAppState.tracking
            val preview = BananaAppState.preview
            val livePeople = BananaAppState.liveFrame?.people
            val targets = BananaAppState.mediaTargets
            modelPools.forEach { (kind, pool) ->
                val isActiveKind = kind == activeKind
                val hasPoseRot = kind != ReplacementModel.BANANA
                pool.forEachIndexed { slot, modelSlot ->
                    val live = if (isActiveKind && tracking) livePeople?.firstOrNull { it.slot == slot } else null
                    val sample = if (isActiveKind && !tracking) targets.getOrNull(slot) else null
                    val position = live?.position ?: sample?.position
                    val scale = live?.scale ?: sample?.scale
                    if (position != null && !preview) {
                        val pose = live?.pose ?: PersonPose()
                        modelSlot.root.components.get<TransformComponent>()?.apply {
                            if (live != null && !emulator) {
                                val fullRot = if (hasPoseRot) {
                                    quatMultiply(
                                        live.rotation,
                                        quatMultiply(quatFromAxisZ(pose.torsoRoll), quatFromAxisY(pose.facingYawOffset)),
                                    )
                                } else {
                                    live.rotation
                                }
                                setPosition(worldRoot.convertPositionFrom(position, null))
                                setQuaternion(worldRoot.convertRotationFrom(fullRot, null))
                            } else {
                                setPosition(position)
                                if (hasPoseRot) {
                                    setQuaternion(quatMultiply(quatFromAxisZ(pose.torsoRoll), quatFromAxisY(pose.facingYawOffset)))
                                }
                            }
                            setScaleVector(scale ?: Vector3(1f, 1f, 1f))
                        }
                        modelSlot.applyPose?.invoke(pose)
                    }
                    modelSlot.root.enabled = isActiveKind && !preview && position != null
                    if (modelSlot.root.enabled) enabledCount++
                }
            }
            var previewEnabled = 0
            previewModels.forEach { (kind, modelSlot) ->
                val show = preview && kind == activeKind
                modelSlot.root.enabled = show
                if (show) previewEnabled++
            }
            BananaAppState.enabledModels = enabledCount + previewEnabled
        },
    )
}

private class PenguinRig(
    private val head: Entity,
    private val leftFlipper: Entity,
    private val rightFlipper: Entity,
) {
    fun applyPose(pose: PersonPose) {
        val frontFactor = kotlin.math.cos(pose.facingYawOffset)
        val relHeadRoll = (pose.headRoll - pose.torsoRoll).coerceIn(-0.45f, 0.45f) * frontFactor
        head.components.get<TransformComponent>()?.setQuaternion(quatFromAxisZ(relHeadRoll))
        val lAngle = maxOf(0.15f, pose.leftArmAngle, pose.leftForearmAngle)
        val rAngle = maxOf(0.15f, pose.rightArmAngle, pose.rightForearmAngle)
        leftFlipper.components.get<TransformComponent>()?.setQuaternion(quatFromAxisZ(lAngle))
        rightFlipper.components.get<TransformComponent>()?.setQuaternion(quatFromAxisZ(-rAngle))
    }
}

private class RabbitRig private constructor(
    private val skeletonPose: SkeletonPoseComponent,
    private val actualJointName: Map<String, String>,
    private val restRot: Map<String, Quat>,
    private val parentWorldRot: Map<String, Quat>,
) {
    fun applyPose(pose: PersonPose) {
        val frontFactor = kotlin.math.cos(pose.facingYawOffset)
        val relHead = (pose.headRoll - pose.torsoRoll).coerceIn(-0.45f, 0.45f) * frontFactor
        rotateBoneAroundRigZ("Head", relHead)

        val lUpperDelta = pose.leftArmAngle - 0.736f
        val lForeDelta = (pose.leftForearmAngle - 0.491f) - lUpperDelta
        rotateBoneAroundRigZ("UpperArm.L", lUpperDelta)
        rotateBoneAroundRigZ("Forearm.L", lForeDelta)

        val rUpperDelta = -(pose.rightArmAngle - 0.736f)
        val rForeDelta = -((pose.rightForearmAngle - 0.491f) - (pose.rightArmAngle - 0.736f))
        rotateBoneAroundRigZ("UpperArm.R", rUpperDelta)
        rotateBoneAroundRigZ("Forearm.R", rForeDelta)

        val lThighDelta = pose.leftThighAngle - 0.04f
        val lShinDelta = (pose.leftShinAngle - 0.06f) - lThighDelta
        rotateBoneAroundRigZ("Thigh.L", lThighDelta)
        rotateBoneAroundRigZ("Shin.L", lShinDelta)

        val rThighDelta = -(pose.rightThighAngle - 0.04f)
        val rShinDelta = -((pose.rightShinAngle - 0.06f) - (pose.rightThighAngle - 0.04f))
        rotateBoneAroundRigZ("Thigh.R", rThighDelta)
        rotateBoneAroundRigZ("Shin.R", rShinDelta)
    }

    private fun rotateBoneAroundRigZ(name: String, deltaRigZ: Float) {
        val key = normJoint(name)
        val actualName = actualJointName[key] ?: return
        val bindLocal = restRot[key] ?: return
        val parentWorld = parentWorldRot[key] ?: Quat.identity()
        val localAxis = rotateVector(quatConjugate(parentWorld), Vector3(0f, 0f, 1f))
        val target = quatMultiply(quatFromAxisAngle(localAxis, deltaRigZ), bindLocal)
        skeletonPose.setJointRotation(actualName, target)
    }

    companion object {
        private fun normJoint(name: String): String = name.replace(".", "")

        private val PARENT_CHAINS = mapOf(
            "Head" to listOf("Hips", "Spine", "Chest", "Neck"),
            "UpperArm.L" to listOf("Hips", "Spine", "Chest"),
            "Forearm.L" to listOf("Hips", "Spine", "Chest", "UpperArm.L"),
            "UpperArm.R" to listOf("Hips", "Spine", "Chest"),
            "Forearm.R" to listOf("Hips", "Spine", "Chest", "UpperArm.R"),
            "Thigh.L" to listOf("Hips"),
            "Shin.L" to listOf("Hips", "Thigh.L"),
            "Thigh.R" to listOf("Hips"),
            "Shin.R" to listOf("Hips", "Thigh.R"),
        )

        fun create(root: Entity): RabbitRig? {
            val skinnedMesh = root.findSkinnedMeshEntity(includeDisabled = true).firstOrNull() ?: return null
            val skeletonPose = SkeletonPoseComponent()
            skinnedMesh.components.set(skeletonPose)
            if (skeletonPose.getJointCount() <= 0) return null
            val actualJointName = mutableMapOf<String, String>()
            val restRot = mutableMapOf<String, Quat>()
            for (rawName in skeletonPose.getJointNames()) {
                val key = normJoint(rawName)
                actualJointName[key] = rawName
                skeletonPose.getJointTransform(rawName)?.quaternion?.let { restRot[key] = it }
            }
            val parentWorldRot = PARENT_CHAINS.entries.associate { (name, chain) ->
                normJoint(name) to chain.fold(Quat.identity()) { acc, joint ->
                    quatMultiply(acc, restRot[normJoint(joint)] ?: Quat.identity())
                }
            }
            return RabbitRig(skeletonPose, actualJointName, restRot, parentWorldRot)
        }
    }
}

private class ModelSlot(
    val root: Entity,
    val applyPose: ((PersonPose) -> Unit)? = null,
)

private suspend fun loadModelSlot(kind: ReplacementModel, parent: Entity): ModelSlot {
    if (kind == ReplacementModel.RABBIT) {
        val pivot = Entity().apply {
            if (components.get<TransformComponent>() == null) {
                components.set(TransformComponent())
            }
            enabled = false
            parent.addChild(this)
        }
        val meshRoot = Entity.loadSuspend(kind.assetUri).apply {
            (components.get<TransformComponent>() ?: TransformComponent().also { components.set(it) })
                .setPosition(Vector3(0f, -0.756f, 0f))
            pivot.addChild(this)
        }
        val rig = RabbitRig.create(meshRoot)
        return ModelSlot(pivot, rig?.let { it::applyPose })
    }
    val root = Entity.loadSuspend(kind.assetUri).apply {
        enabled = false
        parent.addChild(this)
    }
    return when (kind) {
        ReplacementModel.PENGUIN -> {
            val head = Entity.loadSuspend("asset://SpatialML/banana/penguin_head.glb").apply {
                components.get<TransformComponent>()?.setPosition(Vector3(0f, 0.50f, 0f))
                root.addChild(this)
            }
            val leftFlipper = Entity.loadSuspend("asset://SpatialML/banana/penguin_flipper_left.glb").apply {
                components.get<TransformComponent>()?.apply {
                    setPosition(Vector3(0.34f, 0.44f, 0.02f))
                    setQuaternion(quatFromAxisZ(0.25f))
                }
                root.addChild(this)
            }
            val rightFlipper = Entity.loadSuspend("asset://SpatialML/banana/penguin_flipper_right.glb").apply {
                components.get<TransformComponent>()?.apply {
                    setPosition(Vector3(-0.34f, 0.44f, 0.02f))
                    setQuaternion(quatFromAxisZ(-0.25f))
                }
                root.addChild(this)
            }
            val rig = PenguinRig(head, leftFlipper, rightFlipper)
            ModelSlot(root, rig::applyPose)
        }
        ReplacementModel.BANANA, ReplacementModel.RABBIT -> ModelSlot(root, null)
    }
}
