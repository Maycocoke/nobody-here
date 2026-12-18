package com.example.bananamr.content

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
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.sense.base.AnchorUpdate
import com.pico.spatial.sense.base.SemanticLabelType
import com.pico.spatial.sense.base.TrackingState
import com.pico.spatial.sense.mesh.MeshAnchor
import com.pico.spatial.sense.mesh.MeshTrackingManager
import java.util.UUID
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

private const val MESH_UPDATE_MIN_INTERVAL_MS = 400L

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
    private val entityMap = mutableMapOf<UUID, Entity>()
    private val meshMap = mutableMapOf<UUID, MeshResource>()
    private val lastUpdateMs = mutableMapOf<UUID, Long>()
    private var occlusionMaterial: UnlitMaterial? = null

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
                Log.i("BananaMR", "spatial_mesh_occlusion_started initial=${initial.size} active=${entityMap.size}")
            } else {
                Log.w("BananaMR", "spatial_mesh_occlusion_state=${MeshTrackingManager.state}")
            }
            collector.join()
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (error: Exception) {
            Log.w("BananaMR", "spatial_mesh_occlusion_unavailable", error)
        } finally {
            collector.cancel()
            withContext(Dispatchers.Main.immediate) {
                clearAll(onCountChanged)
                try {
                    MeshTrackingManager.stop()
                } catch (error: Exception) {
                    Log.w("BananaMR", "spatial_mesh_stop_failed", error)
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
        val existing = entityMap[uuid]
        if (existing != null) {
            existing.components.get<ModelComponent>()?.mesh = mesh
            meshMap.put(uuid, mesh)?.close()
            existing.components.get<TransformComponent>()?.apply {
                setPosition(pos)
                setQuaternion(rot)
            }
        } else {
            val entity = ModelEntity(mesh, ensureMaterial()).apply {
                components.set(DrawOrderGroupComponent(occlusionGroup, 0))
                components.get<TransformComponent>()?.apply {
                    setPosition(pos)
                    setQuaternion(rot)
                }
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
            Log.w("BananaMR", "spatial_mesh_build_failed uuid=${anchor.anchorUUID}", error)
            null
        }
    }

    private fun removeAnchor(uuid: UUID, onCountChanged: (Int) -> Unit) {
        entityMap.remove(uuid)?.destroy(true)
        meshMap.remove(uuid)?.close()
        lastUpdateMs.remove(uuid)
        onCountChanged(entityMap.size)
    }

    private fun clearAll(onCountChanged: (Int) -> Unit) {
        entityMap.values.forEach { it.destroy(true) }
        entityMap.clear()
        meshMap.values.forEach { it.close() }
        meshMap.clear()
        lastUpdateMs.clear()
        onCountChanged(0)
    }
}
