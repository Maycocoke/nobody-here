package com.example.bananamr.content

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.content.pm.PackageManager
import android.os.Build
import android.os.SystemClock
import android.util.Log
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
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
import com.pico.spatial.core.ecs.DrawOrderGroup
import com.pico.spatial.core.ecs.DrawOrderGroupComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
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
import java.util.Locale
import kotlin.math.hypot
import kotlin.math.sqrt
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private const val DIAGNOSTIC_TAG = "BananaMRDiag"
private const val SPATIAL_DATA_PERMISSION = "com.picovr.permission.SPATIAL_DATA"

internal object BananaAppState {
    var tracking by mutableStateOf(false)
    var occlusionEnabled by mutableStateOf(true)
    var occlusionMeshCount by mutableStateOf(0)
    var menuOpen by mutableStateOf(false)
    var liveFrame by mutableStateOf<LiveTrackingFrame?>(null)
    var statusMessage by mutableStateOf<String?>(null)
    var enabledModels by mutableStateOf(0)
    val poseHistory = StagePoseHistory()
}

private fun isEmulatorDevice(): Boolean =
    Build.DEVICE.startsWith("pico_spaceos_emulator") ||
        Build.FINGERPRINT.contains("pico_spaceos_emulator")

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}

@Composable
fun BananaSpatialStage() {
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val spatialNavigator = LocalSpatialNavigator.current
    val coroutineScope = rememberCoroutineScope()
    val emulator = isEmulatorDevice()
    var rabbitPool by remember { mutableStateOf<List<ModelSlot>>(emptyList()) }

    fun hasPermission(permission: String): Boolean =
        ContextCompat.checkSelfPermission(context, permission) == PackageManager.PERMISSION_GRANTED

    val trackingPermissions = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        val cameraGranted = hasPermission(Manifest.permission.CAMERA)
        val spatialGranted = hasPermission(SPATIAL_DATA_PERMISSION)
        val granted = cameraGranted && spatialGranted
        BananaAppState.tracking = granted
        BananaAppState.statusMessage = when {
            !cameraGranted -> "请在应用权限中允许相机"
            !spatialGranted -> "请在应用权限中允许空间数据"
            else -> null
        }
        Log.i("BananaMR", "tracking_permissions camera=$cameraGranted spatial_data=$spatialGranted")
    }

    fun requestOrEnableTracking() {
        val missing = listOf(Manifest.permission.CAMERA, SPATIAL_DATA_PERMISSION).filterNot(::hasPermission)
        if (missing.isEmpty()) {
            BananaAppState.statusMessage = null
            BananaAppState.tracking = true
        } else {
            trackingPermissions.launch(missing.toTypedArray())
        }
    }

    fun exitApp() {
        BananaAppState.tracking = false
        BananaAppState.liveFrame = null
        BananaAppState.menuOpen = false
        BananaAppState.statusMessage = null
        coroutineScope.launch {
            try {
                spatialNavigator.closeStage()
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.w("BananaMR", "close_stage_failed", error)
            }
            context.findActivity()?.finishAffinity()
        }
    }

    LaunchedEffect(Unit) {
        if (!emulator) {
            requestOrEnableTracking()
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            BananaAppState.tracking = false
            BananaAppState.menuOpen = false
            BananaAppState.liveFrame = null
            BananaAppState.statusMessage = null
        }
    }

    LaunchedEffect(BananaAppState.tracking, lifecycle) {
        if (!BananaAppState.tracking) {
            BananaAppState.liveFrame = null
            return@LaunchedEffect
        }
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            try {
                trackPeople(
                    context.applicationContext,
                    BananaAppState.poseHistory,
                    { ReplacementModel.RABBIT },
                    { /* keep HUD compact; failures update statusMessage below */ },
                    { BananaAppState.liveFrame = it },
                )
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMR", "SpatialML unavailable", error)
                BananaAppState.liveFrame = null
                BananaAppState.tracking = false
                BananaAppState.statusMessage = if (!hasPermission(SPATIAL_DATA_PERMISSION)) {
                    "请在应用权限中允许空间数据"
                } else {
                    "透视追踪启动失败"
                }
            } finally {
                BananaAppState.liveFrame = null
            }
        }
    }

    LaunchedEffect(BananaAppState.tracking, lifecycle) {
        if (!BananaAppState.tracking) return@LaunchedEffect
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            while (true) {
                val frame = BananaAppState.liveFrame
                val headPos = BananaAppState.poseHistory.at(Long.MAX_VALUE)?.position
                val headStr = headPos?.let {
                    String.format(Locale.US, "(%.2f,%.2f,%.2f)", it.x, it.y, it.z)
                } ?: "na"
                val peoplePreview = frame?.people?.take(2)?.joinToString(" | ") { person ->
                    val dist = headPos?.let { h ->
                        val dx = person.position.x - h.x
                        val dy = person.position.y - h.y
                        val dz = person.position.z - h.z
                        sqrt(dx * dx + dy * dy + dz * dz)
                    }
                    String.format(
                        Locale.US,
                        "#%d pos=(%.2f,%.2f,%.2f) scale=(%.2f,%.2f,%.2f) dist=%s",
                        person.id,
                        person.position.x,
                        person.position.y,
                        person.position.z,
                        person.scale.x,
                        person.scale.y,
                        person.scale.z,
                        dist?.let { String.format(Locale.US, "%.2fm", it) } ?: "na",
                    )
                } ?: "none"
                Log.i(
                    DIAGNOSTIC_TAG,
                    "cand=${frame?.candidates ?: -1} depth=${frame?.validDepth ?: -1} " +
                        "people=${frame?.people?.size ?: 0} enabled=${BananaAppState.enabledModels} " +
                        "pool=${rabbitPool.size} rigs=${rabbitPool.count { it.applyPose != null }} " +
                        "pose3d=${if (frame?.hasPose3d == true) 1 else 0} " +
                        "occ=${BananaAppState.occlusionMeshCount} " +
                        "infer_ms=${frame?.inferMs ?: -1} head=$headStr top=[$peoplePreview]",
                )
                delay(1000)
            }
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

    val activeColors = ButtonDefaults.buttonColors(
        containerColor = Color(0xFFD99B00),
        contentColor = Color(0xFF1A1400),
    )
    val defaultColors = ButtonDefaults.buttonColors()

    val floatingHud = attachmentPanelComponent {
        PicoTheme {
            val active = BananaAppState.tracking
            val dotColor = if (active) Color(0xFF4ADE80) else Color(0xFF9CA3AF)
            if (!BananaAppState.menuOpen) {
                Button(
                    onClick = { BananaAppState.menuOpen = true },
                    size = ButtonDefaults.buttonSize(width = 188.dp, height = 60.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = Color(0xD9161820),
                        contentColor = Color(0xFFF5F7FA),
                    ),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .size(10.dp)
                                .background(color = dotColor, shape = CircleShape),
                        )
                        Text(
                            text = "兔子 · 菜单",
                            fontSize = 18.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }
                }
            } else {
                Column(
                    modifier = Modifier
                        .width(336.dp)
                        .background(
                            color = Color(0xE8161820),
                            shape = RoundedCornerShape(24.dp),
                        )
                        .border(
                            width = 1.dp,
                            color = Color(0x33FFFFFF),
                            shape = RoundedCornerShape(24.dp),
                        )
                        .padding(20.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(10.dp)
                                    .background(color = dotColor, shape = CircleShape),
                            )
                            Text(
                                text = "兔子透视",
                                fontSize = 19.sp,
                                fontWeight = FontWeight.Bold,
                                color = Color(0xFFF5F7FA),
                            )
                            Text(
                                text = when {
                                    !active -> "已暂停"
                                    BananaAppState.enabledModels > 0 -> "运行中 · ${BananaAppState.enabledModels}人"
                                    else -> "运行中 · 寻人中"
                                },
                                fontSize = 14.sp,
                                color = dotColor,
                            )
                        }
                        Button(
                            onClick = { BananaAppState.menuOpen = false },
                            size = ButtonDefaults.buttonSize(width = 76.dp, height = 40.dp),
                            colors = defaultColors,
                        ) {
                            Text(text = "收起", fontSize = 15.sp)
                        }
                    }

                    Button(
                        onClick = {
                            if (active) {
                                BananaAppState.tracking = false
                                BananaAppState.liveFrame = null
                                BananaAppState.statusMessage = null
                            } else {
                                requestOrEnableTracking()
                            }
                        },
                        size = ButtonDefaults.buttonSize(width = 296.dp, height = 64.dp),
                        colors = if (active) activeColors else defaultColors,
                    ) {
                        Text(
                            text = if (active) "关闭兔子替换" else "开启兔子替换",
                            fontSize = 18.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                    }

                    Button(
                        onClick = { BananaAppState.occlusionEnabled = !BananaAppState.occlusionEnabled },
                        size = ButtonDefaults.buttonSize(width = 296.dp, height = 56.dp),
                        colors = defaultColors,
                    ) {
                        val occLabel = if (BananaAppState.occlusionEnabled) {
                            "环境遮挡：开 (${BananaAppState.occlusionMeshCount})"
                        } else {
                            "环境遮挡：关"
                        }
                        Text(text = occLabel, fontSize = 16.sp)
                    }

                    Button(
                        onClick = ::exitApp,
                        size = ButtonDefaults.buttonSize(width = 296.dp, height = 58.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = Color(0xCC5C1F26),
                            contentColor = Color(0xFFFFD8DC),
                        ),
                    ) {
                        Text(text = "退出应用", fontSize = 17.sp)
                    }

                    BananaAppState.statusMessage?.let { msg ->
                        Text(
                            text = msg,
                            fontSize = 14.sp,
                            color = Color(0xFFFBBF24),
                            maxLines = 2,
                        )
                    }
                }
            }
        }
    }

    val worldRoot = remember { Entity() }
    val occlusionDrawGroup = remember { DrawOrderGroup.create() }
    val occlusionController = remember(worldRoot, occlusionDrawGroup) {
        SpatialMeshOcclusionController(worldRoot, occlusionDrawGroup)
    }

    LaunchedEffect(BananaAppState.tracking, BananaAppState.occlusionEnabled, lifecycle) {
        if (emulator || !BananaAppState.tracking || !BananaAppState.occlusionEnabled) {
            BananaAppState.occlusionMeshCount = 0
            return@LaunchedEffect
        }
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            occlusionController.runWhileActive { count ->
                BananaAppState.occlusionMeshCount = count
            }
        }
    }
    val hudEntity = remember {
        Entity().apply {
            components.set(TransformComponent())
            components[AttachmentPanelComponent::class.java] = floatingHud
        }
    }
    var hudPos by remember { mutableStateOf<Vector3?>(null) }
    var hudFollowing by remember { mutableStateOf(false) }
    var lastHorizFwdX by remember { mutableStateOf(0f) }
    var lastHorizFwdZ by remember { mutableStateOf(-1f) }

    SpatialView(
        modifier = Modifier.size(1.dp),
        initial = { content, _ ->
            content.addEntity(worldRoot)
            if (emulator) {
                val hudAnchor = AnchorEntity(AnchorTarget.createCameraTarget()).apply {
                    components.get<AnchorComponent>()?.apply {
                        positionOffset = Vector3(0.30f, -0.22f, -1.05f)
                        trackingMode = AnchorComponent.TrackingMode.ONCE
                    }
                    addChild(hudEntity)
                }
                content.addEntity(hudAnchor)
            } else {
                worldRoot.addChild(hudEntity)
            }
            try {
                val pool = List(MAX_PEOPLE) { loadModelSlot(ReplacementModel.RABBIT, worldRoot, occlusionDrawGroup) }
                rabbitPool = pool
                Log.i("BananaMR", "rabbit_models_loaded slots=$MAX_PEOPLE")
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                Log.e("BananaMR", "rabbit_model_failed", error)
                BananaAppState.statusMessage = "3D 模型加载失败"
            }
        },
        update = { _, _ ->
            if (!emulator) {
                BananaAppState.poseHistory.at(Long.MAX_VALUE)?.let { headPose ->
                    val fwdRaw = rotateVector(headPose.rotation, Vector3(0f, 0f, -1f))
                    val fwdLen = hypot(fwdRaw.x, fwdRaw.z)
                    if (fwdLen > 1e-4f) {
                        lastHorizFwdX = fwdRaw.x / fwdLen
                        lastHorizFwdZ = fwdRaw.z / fwdLen
                    }
                    val fwdX = lastHorizFwdX
                    val fwdZ = lastHorizFwdZ
                    val rightX = -fwdZ
                    val rightZ = fwdX
                    val tx = headPose.position.x + fwdX * 1.10f + rightX * 0.34f
                    val ty = headPose.position.y - 0.24f
                    val tz = headPose.position.z + fwdZ * 1.10f + rightZ * 0.34f

                    val cur = hudPos
                    val nextPos = if (cur == null) {
                        Vector3(tx, ty, tz)
                    } else {
                        val dx = cur.x - headPose.position.x
                        val dz = cur.z - headPose.position.z
                        val hLen = hypot(dx, dz)
                        val cosAngle = if (hLen > 1e-4f) (dx * fwdX + dz * fwdZ) / hLen else 1f
                        val distToTarget = sqrt(
                            (tx - cur.x) * (tx - cur.x) +
                                (ty - cur.y) * (ty - cur.y) +
                                (tz - cur.z) * (tz - cur.z),
                        )
                        if (BananaAppState.menuOpen) {
                            hudFollowing = distToTarget > 1.20f || cosAngle < 0.34f
                        } else {
                            if (!hudFollowing && (cosAngle < 0.906f || distToTarget > 0.35f)) {
                                hudFollowing = true
                            } else if (hudFollowing && distToTarget < 0.04f) {
                                hudFollowing = false
                            }
                        }
                        if (hudFollowing) {
                            val alpha = 0.08f
                            Vector3(
                                cur.x + (tx - cur.x) * alpha,
                                cur.y + (ty - cur.y) * alpha,
                                cur.z + (tz - cur.z) * alpha,
                            )
                        } else {
                            cur
                        }
                    }
                    hudPos = nextPos
                    hudEntity.components.get<TransformComponent>()?.apply {
                        setPosition(worldRoot.convertPositionFrom(nextPos, null))
                        setQuaternion(worldRoot.convertRotationFrom(yawFacingHead(nextPos, headPose.position), null))
                    }
                }
            }

            var enabledCount = 0
            val tracking = BananaAppState.tracking
            val liveFrame = BananaAppState.liveFrame
            val livePeople = liveFrame?.people
            val dtRender = if (liveFrame != null) {
                ((SystemClock.elapsedRealtime() - liveFrame.receivedAtMs) / 1000f).coerceIn(0f, 0.055f)
            } else {
                0f
            }
            rabbitPool.forEachIndexed { slot, modelSlot ->
                val live = if (tracking) livePeople?.firstOrNull { it.slot == slot } else null
                val position = live?.position
                if (live != null && position != null) {
                    val pose = live.pose
                    val vx = live.velocity.x
                    val vy = live.velocity.y
                    val vz = live.velocity.z
                    val vSpeed = sqrt(vx * vx + vy * vy + vz * vz)
                    val renderPos = if (vSpeed > 0.20f && dtRender > 0f) {
                        val step = (vSpeed * dtRender).coerceAtMost(0.10f) / vSpeed
                        Vector3(position.x + vx * step, position.y + vy * step, position.z + vz * step)
                    } else {
                        position
                    }
                    val torsoOnlyRot = quatMultiply(
                        quatFromAxisZ(pose.torsoRoll),
                        quatMultiply(
                            quatFromAxisY(pose.facingYawOffset),
                            quatFromAxisX(pose.pose3d?.torsoPitch ?: 0f),
                        ),
                    )
                    modelSlot.root.components.get<TransformComponent>()?.apply {
                        val fullRot = quatMultiply(live.rotation, torsoOnlyRot)
                        setPosition(worldRoot.convertPositionFrom(renderPos, null))
                        setQuaternion(worldRoot.convertRotationFrom(fullRot, null))
                        setScaleVector(live.scale)
                    }
                    modelSlot.root.enabled = true
                    modelSlot.applyPose?.invoke(pose, torsoOnlyRot)
                    enabledCount++
                } else {
                    modelSlot.root.enabled = false
                }
            }
            BananaAppState.enabledModels = enabledCount
        },
    )
}

private class PenguinRig(
    private val head: Entity,
    private val leftFlipper: Entity,
    private val rightFlipper: Entity,
) {
    fun applyPose(pose: PersonPose, @Suppress("UNUSED_PARAMETER") torsoOnlyRot: Quat = Quat.identity()) {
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
    private val bindWorldRot: Map<String, Quat>,
) {
    private val dirCache = mutableMapOf<String, Pair<Vector3, Long>>()

    fun applyPose(pose: PersonPose, torsoOnlyRot: Quat = Quat.identity()) {
        val pose3d = pose.pose3d
        if (pose3d != null && pose3d.joints.size >= Pose3DReadback.JOINT_COUNT) {
            applyPose3D(pose, pose3d, torsoOnlyRot)
            return
        }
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

    private fun applyPose3D(pose: PersonPose, pose3d: Pose3D, torsoOnlyRot: Quat) {
        val curWorld = mutableMapOf<String, Quat>()
        for (base in listOf("Hips", "Spine", "Chest", "Neck")) {
            val key = normJoint(base)
            val bw = bindWorldRot[key] ?: continue
            curWorld[key] = quatMultiply(torsoOnlyRot, bw)
        }

        val headKey = normJoint("Head")
        val actualHead = actualJointName[headKey]
        val headBind = restRot[headKey]
        if (actualHead != null && headBind != null) {
            val frontFactor = kotlin.math.cos(pose.facingYawOffset)
            val relHeadRoll = (pose.headRoll - pose.torsoRoll).coerceIn(-0.45f, 0.45f) * frontFactor
            val rRig = quatMultiply(
                quatFromAxisY(pose3d.headYaw),
                quatMultiply(quatFromAxisZ(relHeadRoll), quatFromAxisX(pose3d.headPitch)),
            )
            val pWorld = parentWorldRot[headKey] ?: Quat.identity()
            val localDelta = quatMultiply(quatConjugate(pWorld), quatMultiply(rRig, pWorld))
            skeletonPose.setJointRotation(actualHead, quatMultiply(localDelta, headBind))
        }

        val poleElbowL = normalizeVec(rotateVector(torsoOnlyRot, Vector3(0.35f, -0.25f, -0.90f)))
        val poleElbowR = normalizeVec(rotateVector(torsoOnlyRot, Vector3(-0.35f, -0.25f, -0.90f)))
        val poleKneeL = normalizeVec(rotateVector(torsoOnlyRot, Vector3(0.15f, 0f, 1f)))
        val poleKneeR = normalizeVec(rotateVector(torsoOnlyRot, Vector3(-0.15f, 0f, 1f)))

        val nowMs = SystemClock.elapsedRealtime()
        val joints = pose3d.joints
        val lArm = solve2BoneIk(joints, 1, 3, 5, 0.313f, 0.260f, 0.28f, 0.25f, poleElbowL)
        aimBone3D("UpperArm.L", "Chest", lArm.upperDir, curWorld, nowMs)
        aimBone3D("Forearm.L", "UpperArm.L", lArm.lowerDir, curWorld, nowMs)

        val rArm = solve2BoneIk(joints, 2, 4, 6, 0.313f, 0.260f, 0.28f, 0.25f, poleElbowR)
        aimBone3D("UpperArm.R", "Chest", rArm.upperDir, curWorld, nowMs)
        aimBone3D("Forearm.R", "UpperArm.R", rArm.lowerDir, curWorld, nowMs)

        val hipsValid = joints[7].confidence >= 0.25f || joints[8].confidence >= 0.25f
        val anklesValid = joints[11].confidence >= 0.25f || joints[12].confidence >= 0.25f
        val legsActive = hipsValid && anklesValid
        val lLeg = if (legsActive) {
            solve2BoneIk(joints, 7, 9, 11, 0.279f, 0.251f, 0.40f, 0.38f, poleKneeL)
        } else {
            TwoBoneDirections(null, null)
        }
        aimBone3D("Thigh.L", "Hips", lLeg.upperDir, curWorld, nowMs)
        aimBone3D("Shin.L", "Thigh.L", lLeg.lowerDir, curWorld, nowMs)

        val rLeg = if (legsActive) {
            solve2BoneIk(joints, 8, 10, 12, 0.279f, 0.251f, 0.40f, 0.38f, poleKneeR)
        } else {
            TwoBoneDirections(null, null)
        }
        aimBone3D("Thigh.R", "Hips", rLeg.upperDir, curWorld, nowMs)
        aimBone3D("Shin.R", "Thigh.R", rLeg.lowerDir, curWorld, nowMs)
    }

    private fun aimBone3D(
        name: String,
        parentName: String,
        worldDirInput: Vector3?,
        curWorld: MutableMap<String, Quat>,
        nowMs: Long,
    ) {
        val key = normJoint(name)
        val pKey = normJoint(parentName)
        val actualName = actualJointName[key] ?: return
        val bindLocal = restRot[key] ?: return
        val pWorld = curWorld[pKey] ?: return

        val resolvedDir = if (worldDirInput != null) {
            dirCache[key] = worldDirInput to nowMs
            worldDirInput
        } else {
            val cached = dirCache[key]
            if (cached != null && nowMs - cached.second <= 150L) {
                cached.first
            } else {
                dirCache.remove(key)
                null
            }
        }

        if (resolvedDir == null) {
            skeletonPose.setJointRotation(actualName, bindLocal)
            curWorld[key] = quatMultiply(pWorld, bindLocal)
            return
        }

        val localTargetDir = normalizeVec(rotateVector(quatConjugate(pWorld), resolvedDir))
        val bindDir = normalizeVec(rotateVector(bindLocal, Vector3(0f, 1f, 0f)))
        val delta = quatFromUnitVectors(bindDir, localTargetDir)
        val target = quatMultiply(delta, bindLocal)
        skeletonPose.setJointRotation(actualName, target)
        curWorld[key] = quatMultiply(pWorld, target)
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

        private val BIND_WORLD_CHAINS = mapOf(
            "Hips" to listOf("Hips"),
            "Spine" to listOf("Hips", "Spine"),
            "Chest" to listOf("Hips", "Spine", "Chest"),
            "Neck" to listOf("Hips", "Spine", "Chest", "Neck"),
        )

        private var rigLogged = false

        fun create(root: Entity): RabbitRig? {
            val skinnedMesh = root.findSkinnedMeshEntity(includeDisabled = true).firstOrNull()
            if (skinnedMesh == null) {
                if (!rigLogged) {
                    rigLogged = true
                    Log.w(DIAGNOSTIC_TAG, "rabbit_rig_null reason=no_skinned_mesh")
                }
                return null
            }
            val skeletonPose = SkeletonPoseComponent()
            skinnedMesh.components.set(skeletonPose)
            val jointCount = skeletonPose.getJointCount()
            if (jointCount <= 0) {
                if (!rigLogged) {
                    rigLogged = true
                    Log.w(DIAGNOSTIC_TAG, "rabbit_rig_null reason=jointCount_$jointCount")
                }
                return null
            }
            val actualJointName = mutableMapOf<String, String>()
            val restRot = mutableMapOf<String, Quat>()
            for (rawName in skeletonPose.getJointNames()) {
                val key = normJoint(rawName)
                actualJointName[key] = rawName
                skeletonPose.getJointTransform(rawName)?.quaternion?.let { restRot[key] = it }
            }
            if (!rigLogged) {
                rigLogged = true
                Log.i(DIAGNOSTIC_TAG, "rabbit_rig joints=$jointCount matched=${actualJointName.size}")
            }
            fun chainRot(chain: List<String>) = chain.fold(Quat.identity()) { acc, joint ->
                quatMultiply(acc, restRot[normJoint(joint)] ?: Quat.identity())
            }
            val parentWorldRot = PARENT_CHAINS.entries.associate { (name, chain) ->
                normJoint(name) to chainRot(chain)
            }
            val bindWorldRot = BIND_WORLD_CHAINS.entries.associate { (name, chain) ->
                normJoint(name) to chainRot(chain)
            }
            return RabbitRig(skeletonPose, actualJointName, restRot, parentWorldRot, bindWorldRot)
        }
    }
}

private class ModelSlot(
    val root: Entity,
    val applyPose: ((PersonPose, Quat) -> Unit)? = null,
)

private suspend fun loadModelSlot(
    kind: ReplacementModel,
    parent: Entity,
    occlusionDrawGroup: DrawOrderGroup? = null,
): ModelSlot {
    if (kind == ReplacementModel.RABBIT) {
        val pivot = Entity().apply {
            if (components.get<TransformComponent>() == null) {
                components.set(TransformComponent())
            }
            parent.addChild(this)
        }
        val meshRoot = Entity.loadSuspend(kind.assetUri).apply {
            (components.get<TransformComponent>() ?: TransformComponent().also { components.set(it) })
                .setPosition(Vector3(0f, -0.756f, 0f))
            pivot.addChild(this)
        }
        if (occlusionDrawGroup != null) {
            meshRoot.findSkinnedMeshEntity(includeDisabled = true).forEach { skinned ->
                skinned.components.set(DrawOrderGroupComponent(occlusionDrawGroup, 1))
            }
            if (meshRoot.components.get<ModelComponent>() != null) {
                meshRoot.components.set(DrawOrderGroupComponent(occlusionDrawGroup, 1))
            }
        }
        val rig = RabbitRig.create(meshRoot)
        pivot.enabled = false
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
