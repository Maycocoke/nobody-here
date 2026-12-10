package com.example.bananamr.content

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.provider.DocumentsContract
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
import com.pico.spatial.core.ecs.anchor.AnchorTarget
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.ui.design.Button
import com.pico.spatial.ui.design.PicoTheme
import com.pico.spatial.ui.design.Text
import com.pico.spatial.ui.foundation.content.SpatialView
import com.pico.spatial.ui.foundation.content.attachmentPanelComponent
import kotlinx.coroutines.CancellationException

@Composable
fun HomeStage() {
    val context = LocalContext.current
    val emulator = Build.DEVICE.startsWith("pico_spaceos_emulator") ||
        Build.FINGERPRINT.contains("pico_spaceos_emulator")
    var preview by remember { mutableStateOf(false) }
    var tracking by remember { mutableStateOf(false) }
    var message by remember {
        mutableStateOf(if (emulator) "选择媒体进行 CPU 检测" else "选择真人跟随或模型预览")
    }
    var target by remember { mutableStateOf<Vector3?>(null) }
    var mediaTarget by remember { mutableStateOf<Vector3?>(null) }
    var media by remember { mutableStateOf<Uri?>(null) }
    val pickMedia = rememberLauncherForActivityResult(MediaDocument()) { uri ->
        if (uri != null) {
            mediaTarget = null
            media = uri
        } else if (media == null) {
            message = "未选择图片或视频"
        }
    }
    fun openMedia(type: String) {
        preview = false
        tracking = false
        target = null
        media = null
        mediaTarget = null
        pickMedia.launch(arrayOf(type))
    }
    LaunchedEffect(media) {
        val uri = media ?: return@LaunchedEffect
        message = "正在用 CPU 检测…"
        try {
            detectFromMedia(context.applicationContext, uri) { position, _ ->
                mediaTarget = position
                message = if (position != null) "CPU 检测到人 · 固定深度" else "CPU 未检测到人"
            }
            if (context.contentResolver.getType(uri)?.startsWith("video/") == true) {
                mediaTarget = null
                message = "视频检测完成"
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.e("BananaMR", "cpu_media_failed", error)
            mediaTarget = null
            message = "无法检测，请尝试其他图片或视频"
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
                Text(text = "大香蕉 MR · v0.1.1")
                Text(text = if (preview) "模型预览（未使用相机）" else message)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    if (!emulator) Button(onClick = {
                        Log.i("BananaMR", "tracking_button pressed active=$tracking")
                        media = null
                        mediaTarget = null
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
                    }) { Text(text = if (tracking) "关闭跟随" else "真人跟随") }
                    Button(onClick = { openMedia("image/*") }) { Text(text = "检测图片") }
                    Button(onClick = { openMedia("video/*") }) { Text(text = "检测视频") }
                    Button(onClick = {
                        preview = !preview
                        tracking = false
                        target = null
                        media = null
                        mediaTarget = null
                        message = if (emulator) "选择媒体进行 CPU 检测" else "选择真人跟随或模型预览"
                        Log.i("BananaMR", "preview=$preview")
                    }) { Text(text = if (preview) "关闭预览" else "预览模型") }
                }
            }
        }
    }
    val anchor = remember {
        AnchorEntity(AnchorTarget.createCameraTarget()).apply {
            components.get<AnchorComponent>()?.trackingMode = AnchorComponent.TrackingMode.CONTINUOUS
        }
    }
    var model by remember { mutableStateOf<Entity?>(null) }
    val position = if (preview) Vector3(0f, -0.1f, -2.1f) else if (tracking) target else mediaTarget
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
            try {
                model = Entity.loadSuspend("asset://SpatialML/banana/banana.glb").apply {
                    enabled = false
                    anchor.addChild(this)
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
            model?.enabled = position != null
        },
    )
}

private class MediaDocument : ActivityResultContracts.OpenDocument() {
    override fun createIntent(context: Context, input: Array<String>): Intent =
        super.createIntent(context, input).apply {
            type = input.single()
            if (type == "video/*") {
                putExtra(
                    DocumentsContract.EXTRA_INITIAL_URI,
                    DocumentsContract.buildDocumentUri("com.android.externalstorage.documents", "primary:Download"),
                )
            }
        }
}
