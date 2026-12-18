package com.example.bananamr

import com.example.bananamr.content.filterNonHumanTriangleIndices
import com.example.bananamr.content.hasHumanSemantics
import com.example.bananamr.content.meshIntersectsPanelSightline
import com.pico.spatial.core.math.Vector3
import com.pico.spatial.sense.base.SemanticLabelType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SpatialMeshOcclusionTest {
    @Test
    fun protectsPanelFromMeshesInFrontOfItAndKeepsMeshesBesideOrBehindIt() {
        val extent = Vector3(.10f, .10f, .10f)
        val eye = Vector3(0f, 0f, 1f)
        val panel = Vector3(0f, 0f, -.4f)
        assertTrue(meshIntersectsPanelSightline(eye, panel, extent, .15f))
        assertFalse(meshIntersectsPanelSightline(eye + Vector3(.5f, 0f, 0f), panel + Vector3(.5f, 0f, 0f), extent, .15f))
        assertFalse(meshIntersectsPanelSightline(eye + Vector3(0f, 0f, 1f), panel + Vector3(0f, 0f, 1f), extent, .15f))
    }

    @Test
    fun filtersOutHumanTrianglesAndPreservesStaticEnvironmentTriangles() {
        val semantics = listOf(
            SemanticLabelType.TABLE,
            SemanticLabelType.TABLE,
            SemanticLabelType.WALL,
            SemanticLabelType.HUMAN,
            SemanticLabelType.FLOOR,
        )
        assertTrue(hasHumanSemantics(semantics))
        // Tri 0: (0,1,2) static table/wall -> keep
        // Tri 1: (1,2,3) touches HUMAN vertex 3 -> drop
        // Tri 2: (0,2,4) static table/wall/floor -> keep
        // Tri 3: (0,4,99) out-of-bounds -> drop
        val indices = listOf(0, 1, 2, 1, 2, 3, 0, 2, 4, 0, 4, 99)
        val filtered = filterNonHumanTriangleIndices(vertexCount = 5, indices = indices, semantics = semantics)
        assertEquals(listOf(0, 1, 2, 0, 2, 4), filtered)
    }

    @Test
    fun preservesValidTrianglesWhenSemanticsUnavailable() {
        assertFalse(hasHumanSemantics(emptyList()))
        val filtered = filterNonHumanTriangleIndices(
            vertexCount = 4,
            indices = listOf(0, 1, 2, 1, 2, 3),
            semantics = emptyList(),
        )
        assertEquals(listOf(0, 1, 2, 1, 2, 3), filtered)
    }
}
