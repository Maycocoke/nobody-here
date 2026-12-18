package nobodyhere.mr.content

import android.os.SystemClock
import android.util.Log
import com.pico.spatial.core.ecs.BoundingBox
import com.pico.spatial.core.ecs.DrawOrderGroup
import com.pico.spatial.core.ecs.DrawOrderGroupComponent
import com.pico.spatial.core.ecs.Entity
import com.pico.spatial.core.ecs.ModelComponent
import com.pico.spatial.core.ecs.ModelEntity
import com.pico.spatial.core.ecs.TransformComponent
import com.pico.spatial.core.ecs.resource.BlendingMode
import com.pico.spatial.core.ecs.resource.MeshModel
import com.pico.spatial.core.ecs.resource.MeshResource
import com.pico.spatial.core.ecs.resource.UnlitMaterial
import com.pico.spatial.core.math.Color4
import com.pico.spatial.core.math.Quat
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.sense.base.AnchorUpdate
import com.pico.spatial.sense.base.SemanticLabelType
import com.pico.spatial.sense.base.TrackingState
import com.pico.spatial.sense.mesh.MeshAnchor
import com.pico.spatial.sense.mesh.MeshTrackingManager
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs

private const val MESH_UPDATE_MIN_INTERVAL_MS = 400L

/** The padded line from the viewer to the panel conservatively covers both eyes and all panel corners. */
internal fun meshIntersectsPanelSightline(start: Vector3, end: Vector3, halfExtent: Vector3, padding: Float): Boolean {
    var enter = 0f
    var exit = 1f
    fun intersectsAxis(origin: Float, target: Float, extent: Float): Boolean {
        val limit = extent + padding
        val step = target - origin
        if (abs(step) < 1e-5f) return abs(origin) <= limit
        val a = (-limit - origin) / step
        val b = (limit - origin) / step
        enter = maxOf(enter, minOf(a, b))
        exit = minOf(exit, maxOf(a, b))
        return enter <= exit
    }
    return intersectsAxis(start.x, end.x, halfExtent.x) &&
        intersectsAxis(start.y, end.y, halfExtent.y) &&
        intersectsAxis(start.z, end.z, halfExtent.z)
}

internal fun hasHumanSemantics(semantics: List<SemanticLabelType>): Boolean =
    semantics.any { it == SemanticLabelType.HUMAN }

internal fun filterNonHumanTriangleIndices(
    vertexCount: Int,
    indices: List<Int>,
    semantics: List<SemanticLabelType>,
): List<Int> {
    if (vertexCount <= 0 || indices.size < 3) return emptyList()
    val hasPerVertexSemantics = semantics.size == vertexCount
    val triCount = indices.size / 3
    val filtered = ArrayList<Int>(triCount * 3)
    for (t in 0 until triCount) {
        val i0 = indices[t * 3]
        val i1 = indices[t * 3 + 1]
        val i2 = indices[t * 3 + 2]
        if (i0 !in 0 until vertexCount || i1 !in 0 until vertexCount || i2 !in 0 until vertexCount) {
            continue
        }
        if (hasPerVertexSemantics && (
                semantics[i0] == SemanticLabelType.HUMAN ||
                    semantics[i1] == SemanticLabelType.HUMAN ||
                    semantics[i2] == SemanticLabelType.HUMAN
                )
        ) {
            continue
        }
        filtered.add(i0)
        filtered.add(i1)
        filtered.add(i2)
    }
    return filtered
}

internal class SpatialMeshOcclusionController(
    private val worldRoot: Entity,
    private val occlusionGroup: DrawOrderGroup,
) {
    private data class MeshBounds(val position: Vector3, val inverseRotation: Quat, val halfExtent: Vector3)
    private data class PanelSightline(val eye: Vector3, val panel: Vector3, val padding: Float) {
        fun intersects(bounds: MeshBounds): Boolean {
            val eyeInMesh = rotateVector(bounds.inverseRotation, eye - bounds.position)
            val panelInMesh = rotateVector(bounds.inverseRotation, panel - bounds.position)
            return meshIntersectsPanelSightline(eyeInMesh, panelInMesh, bounds.halfExtent, padding)
        }
    }

    private val entityMap = mutableMapOf<UUID, Entity>()
    private val meshMap = mutableMapOf<UUID, MeshResource>()
    private val boundsMap = mutableMapOf<UUID, MeshBounds>()
    private val lastUpdateMs = mutableMapOf<UUID, Long>()
    private var occlusionMaterial: UnlitMaterial? = null
    private var panelSightline: PanelSightline? = null

    fun keepPanelVisible(eye: Vector3, panel: Vector3, halfDiagonal: Float) {
        val sightline = PanelSightline(
            worldRoot.convertPositionFrom(eye, null),
            worldRoot.convertPositionFrom(panel, null),
            halfDiagonal + 0.04f,
        )
        if (sightline == panelSightline) return
        panelSightline = sightline
        for ((id, bounds) in boundsMap) {
            entityMap[id]?.let { updateMeshVisibility(it, bounds) }
        }
    }

    private fun updateMeshVisibility(entity: Entity, bounds: MeshBounds) {
        val visible = panelSightline?.intersects(bounds) != true
        if (entity.selfEnabled != visible) entity.enabled = visible
    }

    private fun ensureMaterial(): UnlitMaterial =
        occlusionMaterial ?: UnlitMaterial.create(BlendingMode.TRANSPARENT).apply {
            setBaseColor(Color4(0f, 0f, 0f, 0f))
            setOpacity(0f)
            setDepthTest(true)
            setDepthWrite(true)
        }.also { occlusionMaterial = it }

    suspend fun runWhileActive(onCountChanged: (Int) -> Unit) = coroutineScope {
        val collector = launch(Dispatchers.Main.immediate) {
            MeshTrackingManager.anchorUpdates().collect { update ->
                if (MeshTrackingManager.state != TrackingState.RUNNING) return@collect
                when (update.event) {
                    AnchorUpdate.Event.ADDED -> upsertAnchor(update.anchor, force = true, onCountChanged = onCountChanged)
                    AnchorUpdate.Event.UPDATED -> upsertAnchor(update.anchor, force = false, onCountChanged = onCountChanged)
                    AnchorUpdate.Event.REMOVED -> removeAnchor(update.anchor.anchorUUID, onCountChanged)
                    AnchorUpdate.Event.LOADED, AnchorUpdate.Event.UNKNOWN -> Unit
                }
            }
        }
        try {
            withContext(Dispatchers.Main.immediate) {
                MeshTrackingManager.start()
            }
            if (MeshTrackingManager.state == TrackingState.RUNNING) {
                val initial = MeshTrackingManager.loadAllAnchors()
                withContext(Dispatchers.Main.immediate) {
                    for (anchor in initial) {
                        upsertAnchor(anchor, force = true, onCountChanged = onCountChanged)
                    }
                }
                Log.i("NobodyHere", "spatial_mesh_occlusion_started initial=${initial.size} active=${entityMap.size}")
            } else {
                Log.w("NobodyHere", "spatial_mesh_occlusion_state=${MeshTrackingManager.state}")
            }
            collector.join()
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.w("NobodyHere", "spatial_mesh_occlusion_unavailable", error)
        } finally {
            withContext(NonCancellable + Dispatchers.Main.immediate) {
                collector.cancelAndJoin()
                clearAll(onCountChanged)
                try {
                    MeshTrackingManager.stop()
                } catch (error: Exception) {
                    Log.w("NobodyHere", "spatial_mesh_stop_failed", error)
                }
            }
        }
    }

    private fun upsertAnchor(
        anchor: MeshAnchor,
        force: Boolean,
        onCountChanged: (Int) -> Unit,
    ) {
        val uuid = anchor.anchorUUID
        val now = SystemClock.elapsedRealtime()
        if (!force && entityMap.containsKey(uuid)) {
            val prev = lastUpdateMs[uuid] ?: 0L
            if (now - prev < MESH_UPDATE_MIN_INTERVAL_MS) return
        }
        lastUpdateMs[uuid] = now

        val mesh = buildOcclusionMesh(anchor)
        if (mesh == null) {
            removeAnchor(uuid, onCountChanged)
            return
        }

        val pos = worldRoot.convertPositionFrom(anchor.transform.position, null)
        val rot = worldRoot.convertRotationFrom(anchor.transform.rotation.toQuat(), null)
        val bounds = MeshBounds(pos, quatConjugate(rot), anchor.boundingBoxSize * 0.5f)
        boundsMap[uuid] = bounds
        val existing = entityMap[uuid]
        if (existing != null) {
            existing.components.get<ModelComponent>()?.mesh = mesh
            meshMap.put(uuid, mesh)?.close()
            existing.components.get<TransformComponent>()?.apply {
                setPosition(pos)
                setQuaternion(rot)
            }
            updateMeshVisibility(existing, bounds)
        } else {
            val entity = ModelEntity(mesh, ensureMaterial()).apply {
                components.set(DrawOrderGroupComponent(occlusionGroup, 0))
                components.get<TransformComponent>()?.apply {
                    setPosition(pos)
                    setQuaternion(rot)
                }
                updateMeshVisibility(this, bounds)
            }
            worldRoot.addChild(entity)
            entityMap[uuid] = entity
            meshMap[uuid] = mesh
            onCountChanged(entityMap.size)
        }
    }

    private fun buildOcclusionMesh(anchor: MeshAnchor): MeshResource? {
        return try {
            if (!hasHumanSemantics(anchor.semantics)) {
                MeshResource.loadFromMeshAnchor(anchor.anchorUUID)
            } else {
                val filteredIndices = filterNonHumanTriangleIndices(
                    vertexCount = anchor.vertices.size,
                    indices = anchor.indices,
                    semantics = anchor.semantics,
                )
                if (filteredIndices.isEmpty()) return null
                val model = MeshModel(positions = anchor.vertices, triangleIndices = filteredIndices)
                val bounds = BoundingBox(
                    center = Vector3.ZERO,
                    halfExtent = Vector3(
                        anchor.boundingBoxSize.x * 0.5f,
                        anchor.boundingBoxSize.y * 0.5f,
                        anchor.boundingBoxSize.z * 0.5f,
                    ),
                )
                MeshResource.createWithMeshModel(
                    model = model,
                    bounds = bounds,
                    name = "occ_${anchor.anchorUUID}",
                )
            }
        } catch (error: Exception) {
            Log.w("NobodyHere", "spatial_mesh_build_failed uuid=${anchor.anchorUUID}", error)
            null
        }
    }

    private fun removeAnchor(uuid: UUID, onCountChanged: (Int) -> Unit) {
        entityMap.remove(uuid)?.destroy(true)
        meshMap.remove(uuid)?.close()
        boundsMap.remove(uuid)
        lastUpdateMs.remove(uuid)
        onCountChanged(entityMap.size)
    }

    private fun clearAll(onCountChanged: (Int) -> Unit) {
        entityMap.values.forEach { it.destroy(true) }
        entityMap.clear()
        meshMap.values.forEach { it.close() }
        meshMap.clear()
        boundsMap.clear()
        lastUpdateMs.clear()
        onCountChanged(0)
    }
}
